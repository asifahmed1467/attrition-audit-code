"""Exp 8 (paired bootstrap, mitigation vs baseline) and Exp 9 (Age audit).
Reads only the saved package results. Same bootstrap style as analyze.py (B=1000, seed 42, resample inside groups)."""
import sys, warnings
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = sys.argv[1] if len(sys.argv) > 1 else "results_rerun"   # folder with the re-run results
sys.path.insert(0, ROOT + "/code")
OUT = ROOT + "/results_extra"; os.makedirs(OUT, exist_ok=True)
import numpy as np, pandas as pd
from common import *
warnings.filterwarnings("ignore")
P = ROOT + "/"
raw, y = load(P + "data/WA_Fn-UseC_-HR-Employee.csv"); N = len(y)
grp = group_labels(raw); mar = raw["MaritalStatus"].astype(str).to_numpy()
oof = pd.concat([pd.read_csv(P + ""+RES+"/cv_oof_predictions.csv"), pd.read_csv(P + ""+RES+"/noSOL_oof.csv")])
fm = pd.concat([pd.read_csv(P + ""+RES+"/cv_fold_metrics.csv"), pd.read_csv(P + ""+RES+"/noSOL_fold_metrics.csv")])
def D(model):
    return oof[oof.model == model].pivot(index="rep", columns="idx", values="pred").to_numpy()
def Pr(model):
    return oof[oof.model == model].pivot(index="rep", columns="idx", values="prob").to_numpy()
B = 1000
def stats_for(pred, idx_map):
    sel, tpr, fpr = [], [], []
    for g, ix in idx_map.items():
        yy = y[ix]; pr = pred[:, ix]
        sel.append(pr.mean()); tpr.append(pr[:, yy == 1].mean() if (yy == 1).any() else np.nan); fpr.append(pr[:, yy == 0].mean())
    gap = lambda v: np.nanmax(v) - np.nanmin(v)
    return dict(dp=gap(sel), tpr=gap(tpr), fpr=gap(fpr))
def maps(labels):
    return {v: np.where(labels == v)[0] for v in np.unique(labels)}

# ---------------- Exp 8 ----------------
rng = np.random.default_rng(SEED)
levels = {"6 groups": maps(grp), "Marital": maps(mar), "Gender": maps(raw["Gender"].astype(str).to_numpy())}
opts = ["XGB-unaware", "XGB-noSOL", "XGB-reweigh", "XGB-groupthr"]
base = D("XGB"); Dm = {m: D(m) for m in opts}
rows = []
for lv, mp in levels.items():
    pt = {m: stats_for(Dm[m], mp) for m in opts}; pb = stats_for(base, mp)
    boots = {m: [] for m in opts}
    for b in range(B):
        bm = {g: rng.choice(ix, len(ix), replace=True) for g, ix in mp.items()}
        sb = stats_for(base, bm)
        for m in opts:
            so = stats_for(Dm[m], bm)
            boots[m].append([so[k] - sb[k] for k in ("dp", "tpr", "fpr")])
    for m in opts:
        bb = np.array(boots[m])
        for j, k in enumerate(("dp", "tpr", "fpr")):
            d = pt[m][k] - pb[k]
            rows.append(dict(level=lv, option=m, metric=k + "_gap", baseline=pb[k], option_value=pt[m][k], diff=d,
                             lo=np.percentile(bb[:, j], 2.5), hi=np.percentile(bb[:, j], 97.5),
                             boot_mean=bb[:, j].mean(), share_boot_below0=(bb[:, j] < 0).mean()))
pd.DataFrame(rows).to_csv(OUT+"/exp8_gap_differences.csv", index=False)
# fold-level paired differences with Nadeau-Bengio correction (same as paper's CIs)
from scipy import stats
K, NTE, NTR = 25, N / 5, N * 4 / 5
rows2 = []
for m in opts:
    for met in ["f1", "pr_auc", "precision", "recall", "roc_auc"]:
        a = fm[fm.model == m].sort_values(["rep", "fold"])[met].to_numpy()
        b0 = fm[fm.model == "XGB"].sort_values(["rep", "fold"])[met].to_numpy()
        d = a - b0; mean = d.mean(); var = d.var(ddof=1)
        se = np.sqrt((1 / K + NTE / NTR) * var); t = stats.t.ppf(0.975, K - 1)
        pv = 2 * stats.t.sf(abs(mean / se), K - 1) if se > 0 else np.nan
        rows2.append(dict(option=m, metric=met, diff=mean, lo=mean - t * se, hi=mean + t * se, p_corrected=pv))
pd.DataFrame(rows2).to_csv(OUT+"/exp8_quality_differences.csv", index=False)

# ---------------- Exp 9: Age ----------------
rng = np.random.default_rng(SEED)
age = raw["Age"].to_numpy()
def band(a, edges, labels):
    return np.array([labels[np.searchsorted(edges, v, side="right")] for v in a])
schemes = {"4 bands": band(age, [30, 40, 50], ["<30", "30-39", "40-49", "50+"]),
           "2 bands": band(age, [40], ["<40", "40+"])}
arows, grows = [], []
for sname, lab in schemes.items():
    mp = maps(lab)
    for mdl in ["XGB", "XGB-unaware", "XGB-noSOL", "XGB-reweigh", "XGB-groupthr", "LR", "RF"]:
        Dd = D(mdl); pb_ = Pr(mdl)
        pt = stats_for(Dd, mp)
        pg = {}
        for g, ix in mp.items():
            yy = y[ix]; pr = Dd[:, ix]
            pg[g] = dict(n=len(ix), leavers=int(yy.sum()), obs=yy.mean(), sel=pr.mean(), tpr=pr[:, yy == 1].mean(),
                         fpr=pr[:, yy == 0].mean(), meanp=pb_[:, ix].mean())
        bg = {g: [] for g in mp}; sg = []
        for b in range(B):
            bm = {g: rng.choice(ix, len(ix), replace=True) for g, ix in mp.items()}
            for g, ix in bm.items():
                yy = y[ix]; pr = Dd[:, ix]
                bg[g].append([pr.mean(), pr[:, yy == 1].mean(), pr[:, yy == 0].mean()])
            s = stats_for(Dd, bm); sg.append([s["dp"], s["tpr"], s["fpr"]])
        for g in mp:
            a = np.array(bg[g]); lo, hi = np.percentile(a, 2.5, axis=0), np.percentile(a, 97.5, axis=0)
            v = pg[g]
            arows.append(dict(scheme=sname, model=mdl, group=g, n=v["n"], leavers=v["leavers"], obs_rate=v["obs"],
                              sel=v["sel"], sel_lo=lo[0], sel_hi=hi[0], tpr=v["tpr"], tpr_lo=lo[1], tpr_hi=hi[1],
                              fpr=v["fpr"], fpr_lo=lo[2], fpr_hi=hi[2], cal_gap=v["meanp"] - v["obs"]))
        sga = np.array(sg)
        r = dict(scheme=sname, model=mdl)
        for j, k in enumerate(("dp", "tpr", "fpr")):
            r[k + "_gap"] = pt[k]; r[k + "_lo"] = np.percentile(sga[:, j], 2.5); r[k + "_hi"] = np.percentile(sga[:, j], 97.5)
        grows.append(r)
pd.DataFrame(arows).to_csv(OUT+"/exp9_age_groups.csv", index=False)
pd.DataFrame(grows).to_csv(OUT+"/exp9_age_gaps.csv", index=False)
print("done")
