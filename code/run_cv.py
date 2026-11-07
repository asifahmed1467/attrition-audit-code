"""Repeated stratified 5x5 CV for LR, RF, XGBoost plus fairness variants.
Usage: python -I run_cv.py <csv> <outdir>"""
import sys, time, json, warnings
import numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import clone
from sklearn import metrics as M
from xgboost import XGBClassifier
import shap

warnings.filterwarnings("ignore")
csv, out = sys.argv[1], sys.argv[2]
raw, y = load(csv)
init_categories(raw)
X = encode(raw)
Xu = encode(raw, unaware=True)
cols, ucols = list(X.columns), list(Xu.columns)
groups = group_labels(raw)
N = len(y)

inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
spw = (y == 0).sum() / (y == 1).sum()
GRIDS = {
    "LR": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
           {"logisticregression__C": [0.01, 0.1, 1, 10]}),
    "RF": (RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=SEED, n_jobs=2),
           {"max_depth": [None, 8], "min_samples_leaf": [1, 5]}),
    "XGB": (XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                          tree_method="hist", random_state=SEED, n_jobs=2),
            {"n_estimators": [200, 400], "max_depth": [2, 4], "scale_pos_weight": [1.0, round(spw, 2)]}),
}


def tune(name, Xtr, ytr, sw=None):
    est, grid = GRIDS[name]
    gs = GridSearchCV(est, grid, scoring="average_precision", cv=inner, n_jobs=1)
    fp = {} if sw is None else {"sample_weight": sw}
    gs.fit(Xtr, ytr, **fp)
    best = clone(est).set_params(**gs.best_params_)
    oof = cross_val_predict(best, Xtr, ytr, cv=inner, method="predict_proba", params=fp)[:, 1]
    thr = best_f1_threshold(ytr, oof)
    t0 = time.time()
    best.fit(Xtr, ytr, **fp)
    ft = time.time() - t0
    return best, thr, oof, gs.best_params_, ft


def score(yt, p, thr):
    pr = (p >= thr).astype(int)
    return dict(roc_auc=M.roc_auc_score(yt, p), pr_auc=M.average_precision_score(yt, p),
                f1=M.f1_score(yt, pr, zero_division=0), bal_acc=M.balanced_accuracy_score(yt, pr),
                recall=M.recall_score(yt, pr, zero_division=0), precision=M.precision_score(yt, pr, zero_division=0),
                accuracy=M.accuracy_score(yt, pr), brier=M.brier_score_loss(yt, p), ece=ece(yt, p), threshold=thr)


def reweigh(g, yy):
    w = np.ones(len(yy))
    for gg in np.unique(g):
        for c in (0, 1):
            m = (g == gg) & (yy == c)
            if m.sum():
                w[m] = (np.mean(g == gg) * np.mean(yy == c)) / m.mean()
    return w


def group_thresholds(gtr, ytr, oof, glob_thr):
    target = ((oof >= glob_thr) & (ytr == 1)).sum() / max((ytr == 1).sum(), 1)
    th = {}
    for gg in GROUPS:
        m = (gtr == gg) & (ytr == 1)
        if m.sum() < 3:
            th[gg] = glob_thr
            continue
        grid = np.linspace(0.05, 0.95, 91)
        tprs = np.array([(oof[m] >= t).mean() for t in grid])
        d = np.abs(tprs - target)
        th[gg] = grid[np.where(d == d.min())[0].max()]
    return th


def counterfactual_frame(r, g_new, med_models=None, base_groups=None):
    """Return a raw copy with Gender/Marital set to g_new; optionally shift mediators."""
    c = r.copy()
    gen, mar = g_new.split("-")
    c["Gender"] = gen
    c["MaritalStatus"] = mar
    if med_models is not None:
        Zold = med_design(r, base_groups)
        Znew = med_design(r, np.array([g_new] * len(r)))
        for m, mdl in med_models.items():
            delta = mdl.predict(Znew) - mdl.predict(Zold)
            if m == "MonthlyIncome":
                c[m] = np.exp(np.log(r[m].to_numpy()) + delta)
            elif m == "JobLevel":
                c[m] = np.clip(np.round(r[m].to_numpy() + delta), 1, 5)
            elif m == "StockOptionLevel":
                c[m] = 0 if mar == "Single" else np.clip(np.round(r[m].to_numpy() + delta), 0, 3)
            else:
                c[m] = np.clip(np.round(r[m].to_numpy() + delta), 0, None)
    return c


def med_design(r, g):
    Z = pd.DataFrame({f"g_{gg}": (g == gg).astype(float) for gg in GROUPS[1:]})
    Z["Age"] = r["Age"].to_numpy()
    Z["Education"] = r["Education"].to_numpy()
    return Z.to_numpy()


def fit_mediators(rtr, gtr, extra=()):
    Z = med_design(rtr, gtr)
    mods = {}
    for m in ["MonthlyIncome", "TotalWorkingYears", "JobLevel", *extra]:
        t = np.log(rtr[m].to_numpy()) if m == "MonthlyIncome" else rtr[m].to_numpy()
        mods[m] = LinearRegression().fit(Z, t)
    return mods


def collapse_shap(sv, columns):
    df = pd.DataFrame(sv, columns=columns)
    out = {}
    for c in columns:
        base = c
        for n in NOMINAL:
            if c.startswith(n + "_"):
                base = n
        out.setdefault(base, []).append(c)
    return pd.DataFrame({b: df[cs].sum(axis=1) for b, cs in out.items()})


rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
rows, oof_rows, params_log = [], [], []
flip_attr = np.zeros((5, N, 6)); flip_med = np.zeros((5, N, 6)); flip_prx = np.zeros((5, N, 6))
p_seed = np.zeros((5, N)); p_ot = np.zeros((5, N)); shap_folds = []

for k, (tr, te) in enumerate(rskf.split(X, y)):
    rep, fold = divmod(k, 5)
    t_start = time.time()
    ytr, yte = y[tr], y[te]
    res = {}
    for name in ["LR", "RF", "XGB"]:
        mdl, thr, oof, bp, ft = tune(name, X.iloc[tr], ytr)
        p = mdl.predict_proba(X.iloc[te])[:, 1]
        res[name] = (mdl, thr, oof, p)
        params_log.append(dict(rep=rep, fold=fold, model=name, params=json.dumps(bp), fit_s=ft))
    # unaware XGB
    mdl_u, thr_u, _, bp_u, ft_u = tune("XGB", Xu.iloc[tr], ytr)
    res["XGB-unaware"] = (mdl_u, thr_u, None, mdl_u.predict_proba(Xu.iloc[te])[:, 1])
    # reweighed XGB (Kamiran and Calders)
    w = reweigh(groups[tr], ytr)
    mdl_w, thr_w, _, bp_w, _ = tune("XGB", X.iloc[tr], ytr, sw=w)
    res["XGB-reweigh"] = (mdl_w, thr_w, None, mdl_w.predict_proba(X.iloc[te])[:, 1])
    # calibrated XGB
    xgb, xthr, xoof, xp = res["XGB"]
    for meth in ["sigmoid", "isotonic"]:
        cal = CalibratedClassifierCV(clone(xgb), method=meth, cv=inner).fit(X.iloc[tr], ytr)
        pc = cal.predict_proba(X.iloc[te])[:, 1]
        res[f"XGB-{meth}"] = (cal, xthr, None, pc)
    for name, (mdl, thr, _, p) in res.items():
        r = score(yte, p, thr); r.update(rep=rep, fold=fold, model=name)
        rows.append(r)
        for i, pi in zip(te, p):
            oof_rows.append((rep, i, name, pi, int(pi >= thr)))
    # group-specific thresholds (post-processing for equal opportunity)
    gth = group_thresholds(groups[tr], ytr, xoof, xthr)
    dec = np.array([xp[j] >= gth[groups[te][j]] for j in range(len(te))]).astype(int)
    r = score(yte, xp, xthr); pr = dec
    r.update(f1=M.f1_score(yte, pr), bal_acc=M.balanced_accuracy_score(yte, pr), recall=M.recall_score(yte, pr),
             precision=M.precision_score(yte, pr, zero_division=0), accuracy=M.accuracy_score(yte, pr),
             threshold=np.nan, rep=rep, fold=fold, model="XGB-groupthr")
    rows.append(r)
    for i, pi, di in zip(te, xp, dec):
        oof_rows.append((rep, i, "XGB-groupthr", pi, int(di)))
    # attribute-flip and mediator-aware flip on aware XGB
    rte = raw.iloc[te].reset_index(drop=True)
    meds = fit_mediators(raw.iloc[tr].reset_index(drop=True), groups[tr])
    meds2 = fit_mediators(raw.iloc[tr].reset_index(drop=True), groups[tr], extra=("StockOptionLevel",))
    for gi, gg in enumerate(GROUPS):
        ca = encode(counterfactual_frame(rte, gg), columns=cols)
        cm = encode(counterfactual_frame(rte, gg, meds, groups[te]), columns=cols)
        flip_attr[rep, te, gi] = xgb.predict_proba(ca)[:, 1]
        flip_med[rep, te, gi] = xgb.predict_proba(cm)[:, 1]
        cp = encode(counterfactual_frame(rte, gg, meds2, groups[te]), columns=cols)
        flip_prx[rep, te, gi] = xgb.predict_proba(cp)[:, 1]
    # references: seed noise and OverTime flip
    alt = clone(xgb).set_params(random_state=SEED + 1000 + k).fit(X.iloc[tr], ytr)
    p_seed[rep, te] = alt.predict_proba(X.iloc[te])[:, 1]
    rot = rte.copy(); rot["OverTime"] = np.where(rot["OverTime"] == "Yes", "No", "Yes")
    p_ot[rep, te] = xgb.predict_proba(encode(rot, columns=cols))[:, 1]
    # SHAP stability
    sv = shap.TreeExplainer(xgb).shap_values(X.iloc[te])
    shap_folds.append(collapse_shap(sv, cols).abs().mean())
    print(f"fold {k+1}/25 done in {time.time()-t_start:.0f}s  XGB AUC={rows[-8]['roc_auc'] if False else M.roc_auc_score(yte, xp):.3f}", flush=True)

pd.DataFrame(rows).to_csv(f"{out}/cv_fold_metrics.csv", index=False)
pd.DataFrame(oof_rows, columns=["rep", "idx", "model", "prob", "pred"]).to_csv(f"{out}/cv_oof_predictions.csv", index=False)
pd.DataFrame(params_log).to_csv(f"{out}/cv_best_params.csv", index=False)
pd.DataFrame(shap_folds).to_csv(f"{out}/shap_importance_per_fold.csv", index=False)
np.savez(f"{out}/flips.npz", flip_attr=flip_attr, flip_med=flip_med, flip_prx=flip_prx, p_seed=p_seed, p_ot=p_ot)
print("done")
