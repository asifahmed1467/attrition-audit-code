"""Exp 10: sensitivity of the proxy-aware flip to the StockOptionLevel (SOL) rule.
Same splits, same XGB tuning as run_cv.py. Rules: A unchanged (=mediator-aware), B current rule,
C sample SOL from target marital group's training distribution, D change SOL only when Single is involved."""
import sys, os, time, warnings
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/code")
OUT = ROOT + "/results_extra"; os.makedirs(OUT, exist_ok=True)
import numpy as np, pandas as pd
from common import *
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.linear_model import LinearRegression
from sklearn.base import clone
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")
csv = ROOT + "/data/WA_Fn-UseC_-HR-Employee.csv"
raw, y = load(csv); init_categories(raw)
X = encode(raw); cols = list(X.columns); groups = group_labels(raw); N = len(y)
inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
spw = (y == 0).sum() / (y == 1).sum()
est = XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                    tree_method="hist", random_state=SEED, n_jobs=2)
grid = {"n_estimators": [200, 400], "max_depth": [2, 4], "scale_pos_weight": [1.0, round(spw, 2)]}

def med_design(r, g):
    Z = pd.DataFrame({f"g_{gg}": (g == gg).astype(float) for gg in GROUPS[1:]})
    Z["Age"] = r["Age"].to_numpy(); Z["Education"] = r["Education"].to_numpy()
    return Z.to_numpy()
def fit_mediators(rtr, gtr, extra=()):
    Z = med_design(rtr, gtr); mods = {}
    for m in ["MonthlyIncome", "TotalWorkingYears", "JobLevel", *extra]:
        t = np.log(rtr[m].to_numpy()) if m == "MonthlyIncome" else rtr[m].to_numpy()
        mods[m] = LinearRegression().fit(Z, t)
    return mods
def cf(r, g_new, med_models, base_groups):
    c = r.copy(); gen, mar = g_new.split("-"); c["Gender"] = gen; c["MaritalStatus"] = mar
    Zold = med_design(r, base_groups); Znew = med_design(r, np.array([g_new] * len(r)))
    for m, mdl in med_models.items():
        delta = mdl.predict(Znew) - mdl.predict(Zold)
        if m == "MonthlyIncome": c[m] = np.exp(np.log(r[m].to_numpy()) + delta)
        elif m == "JobLevel": c[m] = np.clip(np.round(r[m].to_numpy() + delta), 1, 5)
        elif m == "StockOptionLevel": c[m] = 0 if mar == "Single" else np.clip(np.round(r[m].to_numpy() + delta), 0, 3)
        else: c[m] = np.clip(np.round(r[m].to_numpy() + delta), 0, None)
    return c

NDRAW = 10
rng = np.random.default_rng(SEED)
R = 5
shape = (R, N, 6)
pB = np.zeros(shape); pA = np.zeros(shape)
dC = np.zeros(shape); dD = np.zeros(shape); decC = np.zeros(shape); decD = np.zeros(shape)
p_own = np.zeros((R, N)); thr_map = np.zeros((R, N))
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
gi_all = np.array([GROUPS.index(g) for g in groups])
for k, (tr, te) in enumerate(rskf.split(X, y)):
    rep, fold = divmod(k, 5); t0 = time.time()
    ytr = y[tr]
    gs = GridSearchCV(est, grid, scoring="average_precision", cv=inner, n_jobs=1).fit(X.iloc[tr], ytr)
    best = clone(est).set_params(**gs.best_params_)
    oofp = cross_val_predict(best, X.iloc[tr], ytr, cv=inner, method="predict_proba")[:, 1]
    thr = best_f1_threshold(ytr, oofp); best.fit(X.iloc[tr], ytr)
    thr_map[rep, te] = thr
    rte = raw.iloc[te].reset_index(drop=True); rtr = raw.iloc[tr].reset_index(drop=True)
    p_own[rep, te] = best.predict_proba(X.iloc[te])[:, 1]
    meds = fit_mediators(rtr, groups[tr]); meds2 = fit_mediators(rtr, groups[tr], extra=("StockOptionLevel",))
    sol_by_mar = {m: rtr.loc[rtr.MaritalStatus == m, "StockOptionLevel"].to_numpy() for m in MARITAL}
    own_mar = rte["MaritalStatus"].to_numpy()
    for gi, gg in enumerate(GROUPS):
        mar = gg.split("-")[1]
        pA[rep, te, gi] = best.predict_proba(encode(cf(rte, gg, meds, groups[te]), columns=cols))[:, 1]
        pB[rep, te, gi] = best.predict_proba(encode(cf(rte, gg, meds2, groups[te]), columns=cols))[:, 1]
        base = cf(rte, gg, meds, groups[te])   # mediators shifted, SOL not touched
        acc_c = np.zeros(len(te)); acc_d = np.zeros(len(te)); dc_c = np.zeros(len(te)); dc_d = np.zeros(len(te))
        for _ in range(NDRAW):
            c = base.copy(); c["StockOptionLevel"] = rng.choice(sol_by_mar[mar], len(te))
            pc = best.predict_proba(encode(c, columns=cols))[:, 1]
            d = base.copy(); sol = rte["StockOptionLevel"].to_numpy().copy()
            if mar == "Single": sol[:] = 0
            else:
                fs = own_mar == "Single"; sol[fs] = rng.choice(sol_by_mar[mar], fs.sum())
            d["StockOptionLevel"] = sol
            pd_ = best.predict_proba(encode(d, columns=cols))[:, 1]
            acc_c += np.abs(pc - p_own[rep, te]); acc_d += np.abs(pd_ - p_own[rep, te])
            dc_c += ((pc >= thr) != (p_own[rep, te] >= thr)); dc_d += ((pd_ >= thr) != (p_own[rep, te] >= thr))
        dC[rep, te, gi] = acc_c / NDRAW; dD[rep, te, gi] = acc_d / NDRAW
        decC[rep, te, gi] = dc_c / NDRAW; decD[rep, te, gi] = dc_d / NDRAW
    print(f"fold {k+1}/25 {time.time()-t0:.0f}s", flush=True)
np.savez(OUT + "/exp10_raw.npz", pA=pA, pB=pB, dC=dC, dD=dD, decC=decC, decD=decD, p_own=p_own, thr_map=thr_map)
print("done")
