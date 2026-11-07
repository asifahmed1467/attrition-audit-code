"""1) Model without Gender, MaritalStatus AND StockOptionLevel (same 5x5 folds, same tuning).
   2) Paired bootstrap: does removing StockOptionLevel change the marital TPR gap?
   3) Proxy checks: StockOptionLevel-only AUC for Single; proxy AUC without StockOptionLevel.
   4) Leak check: whole pipeline on shuffled labels (expect ROC-AUC about 0.5).
   5) Independent recomputation of headline numbers from the saved out-of-fold predictions.
Usage: python -I run_noSOL_and_checks.py <csv> <outdir>"""
import sys, time, json, warnings
import numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn import metrics as M
from xgboost import XGBClassifier
from scipy import stats
warnings.filterwarnings("ignore")
csv, out = sys.argv[1], sys.argv[2]
raw, y = load(csv); init_categories(raw)
N = len(y); prev = y.mean()
Xu = encode(raw, unaware=True)
Xn = Xu.drop(columns=["StockOptionLevel"])
inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
spw = (y == 0).sum() / (y == 1).sum()
XGB = XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                    tree_method="hist", random_state=SEED, n_jobs=2)
XGRID = {"n_estimators": [200, 400], "max_depth": [2, 4], "scale_pos_weight": [1.0, round(spw, 2)]}
LR = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
LGRID = {"logisticregression__C": [0.01, 0.1, 1, 10]}


def tune(est, grid, Xtr, ytr):
    gs = GridSearchCV(est, grid, scoring="average_precision", cv=inner, n_jobs=1).fit(Xtr, ytr)
    best = clone(est).set_params(**gs.best_params_)
    oof = cross_val_predict(best, Xtr, ytr, cv=inner, method="predict_proba")[:, 1]
    thr = best_f1_threshold(ytr, oof)
    best.fit(Xtr, ytr)
    return best, thr


def run_cv(X, yy, est, grid, name, seed_split=SEED):
    rows, oofr = [], []
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed_split)
    for k, (tr, te) in enumerate(rskf.split(X, yy)):
        rep, fold = divmod(k, 5)
        m, thr = tune(est, grid, X.iloc[tr], yy[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]; pr = (p >= thr).astype(int); yt = yy[te]
        rows.append(dict(model=name, rep=rep, fold=fold, roc_auc=M.roc_auc_score(yt, p), pr_auc=M.average_precision_score(yt, p),
                         f1=M.f1_score(yt, pr, zero_division=0), recall=M.recall_score(yt, pr, zero_division=0),
                         precision=M.precision_score(yt, pr, zero_division=0), brier=M.brier_score_loss(yt, p),
                         ece=ece(yt, p), threshold=thr))
        oofr += [(rep, i, name, pi, int(pi >= thr)) for i, pi in zip(te, p)]
    return pd.DataFrame(rows), pd.DataFrame(oofr, columns=["rep", "idx", "model", "prob", "pred"])


K, NTE, NTR = 25, N / 5, N * 4 / 5
def cci(v):
    v = np.asarray(v); m = v.mean(); se = np.sqrt((1 / K + NTE / NTR) * v.var(ddof=1)); t = stats.t.ppf(0.975, K - 1)
    return m, m - t * se, m + t * se

t0 = time.time()
# ---------------- 1. model without StockOptionLevel ----------------
fm_n, oof_n = run_cv(Xn, y, XGB, XGRID, "XGB-noSOL")
fm_n.to_csv(f"{out}/noSOL_fold_metrics.csv", index=False); oof_n.to_csv(f"{out}/noSOL_oof.csv", index=False)
print("noSOL done", round(time.time() - t0), "s", flush=True)
perf = {}
for mname in ["roc_auc", "pr_auc", "f1", "recall", "precision", "brier", "ece"]:
    perf[mname] = cci(fm_n[mname])
pd.DataFrame(perf, index=["mean", "lo", "hi"]).T.to_csv(f"{out}/noSOL_performance.csv")

# ---------------- 2. paired bootstrap on marital gaps ----------------
oof_all = pd.read_csv(f"{out}/cv_oof_predictions.csv")
def mats(df, model):
    s = df[df.model == model]
    return (s.pivot(index="rep", columns="idx", values="prob").to_numpy(), s.pivot(index="rep", columns="idx", values="pred").to_numpy())
models = {"XGB": mats(oof_all, "XGB"), "XGB-unaware": mats(oof_all, "XGB-unaware"), "XGB-noSOL": mats(oof_n, "XGB-noSOL")}
mar = raw["MaritalStatus"].astype(str).to_numpy(); gen = raw["Gender"].astype(str).to_numpy()
grp = group_labels(raw)
def gaps(D, idx_map):
    tpr, fpr, sel = [], [], []
    for g, ix in idx_map.items():
        yy = y[ix]; pr = D[:, ix]
        tpr.append(pr[:, yy == 1].mean()); fpr.append(pr[:, yy == 0].mean()); sel.append(pr.mean())
    return dict(tpr=max(tpr) - min(tpr), fpr=max(fpr) - min(fpr), dp=max(sel) - min(sel))
def idxmap(v): return {u: np.where(v == u)[0] for u in np.unique(v)}
levels = {"MaritalStatus": idxmap(mar), "Gender": idxmap(gen), "Intersectional": idxmap(grp)}
rng = np.random.default_rng(SEED + 7)
B = 1000
point = {(m, l): gaps(models[m][1], im) for m in models for l, im in levels.items()}
boots = {(m, l): [] for m in models for l in levels}
for b in range(B):
    for l, im in levels.items():
        rs = {u: rng.choice(ix, len(ix), replace=True) for u, ix in im.items()}
        for m in models:
            boots[(m, l)].append(gaps(models[m][1], rs))
rows = []
for (m, l), pt in point.items():
    bb = pd.DataFrame(boots[(m, l)])
    for metric in ["tpr", "fpr", "dp"]:
        rows.append(dict(model=m, level=l, metric=metric, gap=pt[metric], lo=np.percentile(bb[metric], 2.5), hi=np.percentile(bb[metric], 97.5)))
pd.DataFrame(rows).to_csv(f"{out}/noSOL_fairness.csv", index=False)
drows = []
for l in levels:
    for a, b2 in [("XGB-noSOL", "XGB-unaware"), ("XGB-noSOL", "XGB")]:
        for metric in ["tpr", "fpr", "dp"]:
            d = np.array([x[metric] for x in boots[(a, l)]]) - np.array([x[metric] for x in boots[(b2, l)]])
            drows.append(dict(level=l, comparison=f"{a} minus {b2}", metric=metric, diff=point[(a, l)][metric] - point[(b2, l)][metric],
                              lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
pd.DataFrame(drows).to_csv(f"{out}/noSOL_paired_diff.csv", index=False)
print("bootstrap done", round(time.time() - t0), "s", flush=True)

# ---------------- 3. proxy checks ----------------
single = (raw["MaritalStatus"] == "Single").astype(int).to_numpy()
sol = raw["StockOptionLevel"].to_numpy()
auc_solonly = M.roc_auc_score(single, -sol)
cv5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
px = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, eval_metric="logloss", random_state=SEED, n_jobs=2)
p_with = cross_val_predict(px, Xu, single, cv=cv5, method="predict_proba")[:, 1]
p_wo = cross_val_predict(px, Xn, single, cv=cv5, method="predict_proba")[:, 1]
pd.DataFrame([dict(check="Single vs other: StockOptionLevel alone (-level)", auc=auc_solonly),
              dict(check="Single vs other: all other features incl. StockOptionLevel", auc=M.roc_auc_score(single, p_with)),
              dict(check="Single vs other: other features WITHOUT StockOptionLevel", auc=M.roc_auc_score(single, p_wo))]).to_csv(f"{out}/noSOL_proxy_checks.csv", index=False)
print("proxy checks done", flush=True)

# ---------------- 4. leak check: shuffled labels ----------------
rs = np.random.default_rng(SEED + 99)
yperm = rs.permutation(y)
Xall = encode(raw)
fm_pxgb, _ = run_cv(Xall, yperm, XGB, XGRID, "XGB-permuted")
fm_plr, _ = run_cv(Xall, yperm, LR, LGRID, "LR-permuted")
pd.concat([fm_pxgb, fm_plr]).to_csv(f"{out}/leakcheck_permuted_folds.csv", index=False)
print("leak check done", round(time.time() - t0), "s", flush=True)

# ---------------- 5. independent recomputation from saved predictions ----------------
fm_all = pd.read_csv(f"{out}/cv_fold_metrics.csv")
rec = []
for mname in ["LR", "RF", "XGB"]:
    s = oof_all[oof_all.model == mname]
    aucs, praucs, briers = [], [], []
    for rep, g in s.groupby("rep"):
        g = g.sort_values("idx"); yy = y[g.idx.to_numpy()]
        aucs.append(M.roc_auc_score(yy, g.prob)); praucs.append(M.average_precision_score(yy, g.prob)); briers.append(M.brier_score_loss(yy, g.prob))
    f = fm_all[fm_all.model == mname]
    rec.append(dict(model=mname, pooled_auc_from_saved_preds=np.mean(aucs), fold_mean_auc_in_table=f.roc_auc.mean(),
                    pooled_prauc=np.mean(praucs), fold_mean_prauc=f.pr_auc.mean(), pooled_brier=np.mean(briers), fold_mean_brier=f.brier.mean()))
pd.DataFrame(rec).to_csv(f"{out}/recompute_check.csv", index=False)
print("ALL DONE", round(time.time() - t0), "s", flush=True)
