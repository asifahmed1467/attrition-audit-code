"""Turn CV outputs into tables (CSV) and figures (PNG).
Usage: python -I analyze.py <csv> <outdir>"""
import sys, warnings
import numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy import stats
from scipy.stats import binomtest
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn import metrics as M
from sklearn.calibration import calibration_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": 0.3})
csv, out = sys.argv[1], sys.argv[2]
raw, y = load(csv)
grp = group_labels(raw)
N = len(y)
prev = y.mean()
fm = pd.read_csv(f"{out}/cv_fold_metrics.csv")
oof = pd.read_csv(f"{out}/cv_oof_predictions.csv")
F = np.load(f"{out}/flips.npz")
rng = np.random.default_rng(SEED)
K, NTE, NTR = 25, N / 5, N * 4 / 5
MAIN = ["LR", "RF", "XGB"]
LABEL = {"LR": "Logistic Regression", "RF": "Random Forest", "XGB": "XGBoost",
         "XGB-unaware": "XGBoost, no sensitive attr.", "XGB-reweigh": "XGBoost + reweighing",
         "XGB-groupthr": "XGBoost + group thresholds", "XGB-sigmoid": "XGBoost + Platt",
         "XGB-isotonic": "XGBoost + isotonic"}


def corrected_ci(v):
    """Nadeau-Bengio corrected t interval for repeated k-fold CV."""
    v = np.asarray(v); m = v.mean(); s2 = v.var(ddof=1)
    se = np.sqrt((1 / K + NTE / NTR) * s2)
    t = stats.t.ppf(0.975, K - 1)
    return m, v.std(ddof=1), m - t * se, m + t * se


def corrected_ttest(d):
    d = np.asarray(d); m = d.mean(); s2 = d.var(ddof=1)
    tstat = m / np.sqrt((1 / K + NTE / NTR) * s2)
    return m, 2 * stats.t.sf(abs(tstat), K - 1)


# ---------- Table: performance (5x5 CV) ----------
mets = ["roc_auc", "pr_auc", "f1", "bal_acc", "recall", "precision", "accuracy", "brier", "ece"]
rows = []
for mdl in MAIN + ["XGB-unaware", "XGB-reweigh", "XGB-groupthr", "XGB-sigmoid", "XGB-isotonic"]:
    s = fm[fm.model == mdl]
    r = {"model": mdl}
    for m in mets:
        mean, sd, lo, hi = corrected_ci(s[m])
        r.update({f"{m}_mean": mean, f"{m}_sd": sd, f"{m}_lo": lo, f"{m}_hi": hi})
    r["threshold_mean"] = s.threshold.mean()
    rows.append(r)
perf = pd.DataFrame(rows)
perf.to_csv(f"{out}/table_performance_cv.csv", index=False)
base = dict(majority_accuracy=1 - prev, pr_auc_no_skill=prev, brier_no_skill=prev * (1 - prev), prevalence=prev,
            n=N, leavers=int(y.sum()))
pd.Series(base).to_csv(f"{out}/baselines.csv")

# ---------- Model comparison tests ----------
crow = []
pairs = [("XGB", "LR"), ("XGB", "RF"), ("LR", "RF")]
for a, b in pairs:
    for m in ["roc_auc", "pr_auc", "f1"]:
        d = fm[fm.model == a][m].to_numpy() - fm[fm.model == b][m].to_numpy()
        md, p = corrected_ttest(d)
        crow.append(dict(test="corrected resampled t (5x5 CV)", pair=f"{a} vs {b}", metric=m, diff=md, p=p))
o0 = oof[oof.rep == 0].pivot(index="idx", columns="model", values="prob").sort_index()
d0 = oof[oof.rep == 0].pivot(index="idx", columns="model", values="pred").sort_index()
for a, b in pairs:
    aucs, diff, p = delong(y.astype(float), o0[a].to_numpy(), o0[b].to_numpy())
    crow.append(dict(test="DeLong (pooled OOF, repeat 1)", pair=f"{a} vs {b}", metric="roc_auc", diff=diff, p=p,
                     auc_a=aucs[0], auc_b=aucs[1]))
    ca = d0[a].to_numpy() == y; cb = d0[b].to_numpy() == y
    bb = int((ca & ~cb).sum()); cc = int((~ca & cb).sum())
    crow.append(dict(test="McNemar exact (pooled OOF, repeat 1)", pair=f"{a} vs {b}", metric="errors",
                     b=bb, c=cc, p=binomtest(min(bb, cc), bb + cc, 0.5).pvalue))
crow.append(dict(test="McNemar exact (original single split, recovered)", pair="RF vs XGB", metric="errors",
                 b=12, c=14, p=binomtest(12, 26, 0.5).pvalue))
comp = pd.DataFrame(crow)
comp.to_csv(f"{out}/table_model_comparison.csv", index=False)

# ---------- Figure: ROC and PR curves (pooled OOF, repeat 1) ----------
styles = {"LR": ("-", "#1b1b1b"), "RF": ("--", "#555555"), "XGB": (":", "#0072B2")}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
for mdl in MAIN:
    ls, c = styles[mdl]
    fpr, tpr, _ = M.roc_curve(y, o0[mdl]); pr, rc, _ = M.precision_recall_curve(y, o0[mdl])
    ax[0].plot(fpr, tpr, ls, color=c, lw=1.6, label=f"{LABEL[mdl]} ({M.roc_auc_score(y, o0[mdl]):.3f})")
    ax[1].plot(rc, pr, ls, color=c, lw=1.6, label=f"{LABEL[mdl]} ({M.average_precision_score(y, o0[mdl]):.3f})")
ax[0].plot([0, 1], [0, 1], color="#999999", lw=0.8)
ax[1].axhline(prev, color="#999999", lw=0.8)
ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
ax[0].legend(fontsize=7.5, loc="lower right"); ax[1].legend(fontsize=7.5, loc="upper right")
plt.tight_layout(); plt.savefig(f"{out}/fig_roc_pr.png", dpi=300); plt.close()

# ---------- Figure: calibration before/after ----------
fig, ax = plt.subplots(figsize=(3.6, 3.4))
for mdl, ls, mk, c in [("XGB", "-", "o", "#1b1b1b"), ("XGB-sigmoid", "--", "s", "#0072B2"),
                       ("XGB-isotonic", ":", "^", "#D55E00")]:
    pt, pp = calibration_curve(y, o0[mdl], n_bins=10, strategy="quantile")
    ax.plot(pp, pt, ls, marker=mk, ms=4, color=c, lw=1.4, label=LABEL[mdl])
ax.plot([0, 1], [0, 1], color="#999999", lw=0.8, label="Perfect")
ax.set(xlabel="Mean predicted probability", ylabel="Observed attrition rate", xlim=(0, 1), ylim=(0, 1))
ax.legend(fontsize=7.5, loc="upper left")
plt.tight_layout(); plt.savefig(f"{out}/fig_calibration.png", dpi=300); plt.close()

# ---------- Calibration table ----------
cal = []
for mdl in ["LR", "RF", "XGB", "XGB-sigmoid", "XGB-isotonic"]:
    s = fm[fm.model == mdl]
    bss = 1 - s.brier / (prev * (1 - prev))
    r = dict(model=mdl)
    for nm, v in [("brier", s.brier), ("bss", bss), ("ece", s.ece), ("roc_auc", s.roc_auc)]:
        mean, sd, lo, hi = corrected_ci(v)
        r.update({f"{nm}_mean": mean, f"{nm}_lo": lo, f"{nm}_hi": hi})
    cal.append(r)
pd.DataFrame(cal).to_csv(f"{out}/table_calibration.csv", index=False)

# ---------- Group fairness with bootstrap ----------
B = 1000
gidx = {g: np.where(grp == g)[0] for g in GROUPS}


def group_stats(probs, preds, idx_map):
    """probs/preds: (R, N). Returns dict group -> metrics averaged over repeats."""
    res = {}
    for g, ix in idx_map.items():
        yy = y[ix]; pr = preds[:, ix]; pb = probs[:, ix]
        pos, neg = yy == 1, yy == 0
        res[g] = dict(sel=pr.mean(), tpr=pr[:, pos].mean() if pos.any() else np.nan,
                      fpr=pr[:, neg].mean(), meanp=pb.mean(), obs=yy.mean())
    return res


def summary(gs):
    sel = [v["sel"] for v in gs.values()]; tpr = [v["tpr"] for v in gs.values()]
    fpr = [v["fpr"] for v in gs.values()]
    return dict(dp_diff=np.nanmax(sel) - np.nanmin(sel), tpr_diff=np.nanmax(tpr) - np.nanmin(tpr),
                fpr_diff=np.nanmax(fpr) - np.nanmin(fpr),
                eo_diff=max(np.nanmax(tpr) - np.nanmin(tpr), np.nanmax(fpr) - np.nanmin(fpr)))


def marginal_maps(attr):
    vals = raw[attr].astype(str).to_numpy()
    return {v: np.where(vals == v)[0] for v in np.unique(vals)}


fair_rows, sum_rows = [], []
for mdl in ["XGB", "XGB-unaware", "XGB-reweigh", "XGB-groupthr", "LR", "RF"]:
    sub = oof[oof.model == mdl]
    P = sub.pivot(index="rep", columns="idx", values="prob").to_numpy()
    D = sub.pivot(index="rep", columns="idx", values="pred").to_numpy()
    point = group_stats(P, D, gidx)
    boots = {g: [] for g in GROUPS}; sboot = []
    mboot = {"Gender": [], "MaritalStatus": []}
    for b in range(B):
        bmap = {g: rng.choice(ix, len(ix), replace=True) for g, ix in gidx.items()}
        gs = group_stats(P, D, bmap)
        for g in GROUPS:
            boots[g].append([gs[g]["sel"], gs[g]["tpr"], gs[g]["fpr"], gs[g]["meanp"] - gs[g]["obs"]])
        sboot.append(list(summary(gs).values()))
        for attr in mboot:
            mm = {k: rng.choice(ix, len(ix), replace=True) for k, ix in marginal_maps(attr).items()}
            mboot[attr].append(list(summary(group_stats(P, D, mm)).values()))
    for g in GROUPS:
        bb = np.array(boots[g]); lo, hi = np.nanpercentile(bb, 2.5, axis=0), np.nanpercentile(bb, 97.5, axis=0)
        v = point[g]
        fair_rows.append(dict(model=mdl, group=g, n=len(gidx[g]), leavers=int(y[gidx[g]].sum()), obs_rate=v["obs"],
                              mean_prob=v["meanp"], sel=v["sel"], sel_lo=lo[0], sel_hi=hi[0], tpr=v["tpr"],
                              tpr_lo=lo[1], tpr_hi=hi[1], fpr=v["fpr"], fpr_lo=lo[2], fpr_hi=hi[2],
                              cal_gap=v["meanp"] - v["obs"], cal_lo=lo[3], cal_hi=hi[3]))
    sp = summary(point); sb = np.array(sboot)
    r = dict(model=mdl, level="intersectional (6 groups)")
    for j, k in enumerate(sp):
        r.update({k: sp[k], f"{k}_lo": np.nanpercentile(sb[:, j], 2.5), f"{k}_hi": np.nanpercentile(sb[:, j], 97.5)})
    sum_rows.append(r)
    for attr in mboot:
        spm = summary(group_stats(P, D, marginal_maps(attr))); mb = np.array(mboot[attr])
        r = dict(model=mdl, level=attr)
        for j, k in enumerate(spm):
            r.update({k: spm[k], f"{k}_lo": np.nanpercentile(mb[:, j], 2.5), f"{k}_hi": np.nanpercentile(mb[:, j], 97.5)})
        sum_rows.append(r)
fair = pd.DataFrame(fair_rows); fair.to_csv(f"{out}/table_group_fairness.csv", index=False)
fsum = pd.DataFrame(sum_rows); fsum.to_csv(f"{out}/table_fairness_summary.csv", index=False)

# ---------- Figure: group TPR / FPR / selection rate for XGB ----------
fx = fair[fair.model == "XGB"].set_index("group").loc[GROUPS]
fig, ax = plt.subplots(figsize=(7.2, 2.9))
xx = np.arange(len(GROUPS)); w = 0.26
for j, (k, lab, hatch, c) in enumerate([("sel", "Selection rate", "", "#bbbbbb"), ("tpr", "TPR (recall)", "///", "#555555"),
                                        ("fpr", "FPR", "...", "#ffffff")]):
    ax.bar(xx + (j - 1) * w, fx[k], w, yerr=[fx[k] - fx[f"{k}_lo"], fx[f"{k}_hi"] - fx[k]], capsize=2,
           color=c, edgecolor="black", hatch=hatch, label=lab, lw=0.7, error_kw=dict(lw=0.8))
ax.set_xticks(xx); ax.set_xticklabels([f"{g}\n(n={int(fx.loc[g,'n'])}, L={int(fx.loc[g,'leavers'])})" for g in GROUPS], fontsize=7.5)
ax.set_ylabel("Rate"); ax.set_ylim(0, 1); ax.legend(fontsize=7.5, ncol=3, loc="upper left")
plt.tight_layout(); plt.savefig(f"{out}/fig_group_fairness.png", dpi=300); plt.close()

# ---------- Attribute flip tests ----------
fa, fmd, fpx = F["flip_attr"], F["flip_med"], F["flip_prx"]
gi_own = np.array([GROUPS.index(g) for g in grp])
P_xgb = oof[oof.model == "XGB"].pivot(index="rep", columns="idx", values="prob").to_numpy()


def mean_abs_flip(arr):
    """Per employee: mean over repeats and over the 5 other groups of |p(flip) - p(own)|."""
    own = arr[:, np.arange(N), gi_own]  # (R, N)
    d = np.abs(arr - own[:, :, None])
    mask = np.ones((N, 6), bool); mask[np.arange(N), gi_own] = False
    return (d * mask[None]).sum(axis=2).mean(axis=0) / 5, d, own


flip_rows = []
dA, rawA, ownA = mean_abs_flip(fa)
dM, _, _ = mean_abs_flip(fmd)
dP, rawP, _ = mean_abs_flip(fpx)
seed_noise = np.abs(P_xgb - F["p_seed"]).mean(axis=0)
ot = np.abs(F["p_ot"] - P_xgb).mean(axis=0)


def boot_mean(v, B=2000):
    bs = [rng.choice(v, len(v)).mean() for _ in range(B)]
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


# decision flips: fraction of employees whose decision changes for at least one flip
thr_map = np.zeros((5, N))
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
for k, (tr, te) in enumerate(rskf.split(np.zeros(N), y)):
    rep, fold = divmod(k, 5)
    thr_map[rep, te] = fm[(fm.model == "XGB") & (fm.rep == rep) & (fm.fold == fold)].threshold.iloc[0]


def decision_flip_rate(arr, ix):
    own_dec = arr[:, np.arange(N), gi_own] >= thr_map
    any_change = ((arr >= thr_map[:, :, None]) != own_dec[:, :, None]).any(axis=2)
    return any_change[:, ix].mean()


for g in GROUPS + ["All"]:
    ix = np.arange(N) if g == "All" else gidx[g]
    r = dict(group=g, n=len(ix))
    for nm, v in [("attr_flip", dA), ("mediator_flip", dM), ("proxy_flip", dP), ("seed_noise", seed_noise),
                  ("overtime_flip", ot)]:
        m, lo, hi = boot_mean(v[ix])
        r.update({nm: m, f"{nm}_lo": lo, f"{nm}_hi": hi})
    r["decision_change_attr"] = decision_flip_rate(fa, ix)
    r["decision_change_proxy"] = decision_flip_rate(fpx, ix)
    flip_rows.append(r)
flips = pd.DataFrame(flip_rows); flips.to_csv(f"{out}/table_flip_tests.csv", index=False)

# directional effects: average signed change when moving everyone to group g (vs own prediction)
dirn = []
for gi, g in enumerate(GROUPS):
    for nm, arr in [("attr", fa), ("proxy", fpx)]:
        d = (arr[:, :, gi] - arr[:, np.arange(N), gi_own]).mean(axis=0)
        m, lo, hi = boot_mean(d)
        dirn.append(dict(target_group=g, version=nm, mean_signed_change=m, lo=lo, hi=hi))
pd.DataFrame(dirn).to_csv(f"{out}/table_flip_directional.csv", index=False)

# ---------- Figure: flip tests ----------
fl = flips.set_index("group").loc[GROUPS + ["All"]]
fig, ax = plt.subplots(figsize=(7.2, 2.7))
xx = np.arange(len(fl)); w = 0.27
for j, (k, lab, hatch, c) in enumerate([("attr_flip", "Attribute flip", "", "#bbbbbb"),
                                        ("mediator_flip", "+ income/level/years", "///", "#777777"),
                                        ("proxy_flip", "+ StockOptionLevel", "", "#222222")]):
    ax.bar(xx + (j - 1) * w, fl[k], w, yerr=[fl[k] - fl[f"{k}_lo"], fl[f"{k}_hi"] - fl[k]], capsize=2, color=c,
           edgecolor="black", hatch=hatch, label=lab, lw=0.7, error_kw=dict(lw=0.8))
ax.axhline(fl.loc["All", "seed_noise"], color="#D55E00", ls="--", lw=1.2, label="Seed-noise reference")
ax.set_xticks(xx); ax.set_xticklabels([g.replace("-", "\n") for g in fl.index], fontsize=7.5)
ax.set_ylabel("Mean |change| in P(leave)"); ax.legend(fontsize=7.2, ncol=2, loc="upper left")
plt.tight_layout(); plt.savefig(f"{out}/fig_flip_tests.png", dpi=300); plt.close()

# ---------- Figure: trade-off ----------
fig, ax = plt.subplots(figsize=(3.6, 3.0))
mk = {"XGB": "o", "XGB-unaware": "s", "XGB-reweigh": "^", "XGB-groupthr": "D", "LR": "v", "RF": "P"}
for mdl in mk:
    f1 = perf.set_index("model").loc[mdl, "f1_mean"]
    e = fsum[(fsum.model == mdl) & (fsum.level == "MaritalStatus")].tpr_diff.iloc[0]
    ax.scatter(e, f1, marker=mk[mdl], s=40, color="black", facecolor="white" if mdl in ("LR", "RF") else "black")
    ax.annotate(LABEL[mdl].replace("XGBoost", "XGB"), (e, f1), fontsize=6.8, xytext=(4, 3), textcoords="offset points")
ax.set(xlabel="TPR gap across marital status", ylabel="F1 (5x5 CV)")
plt.tight_layout(); plt.savefig(f"{out}/fig_tradeoff.png", dpi=300); plt.close()

# ---------- SHAP stability ----------
sh = pd.read_csv(f"{out}/shap_importance_per_fold.csv")
ranks = sh.rank(axis=1, ascending=False)
stab = pd.DataFrame({"mean_abs_shap": sh.mean(), "sd": sh.std(), "mean_rank": ranks.mean(),
                     "top5_freq": (ranks <= 5).mean()}).sort_values("mean_abs_shap", ascending=False)
stab.to_csv(f"{out}/table_shap_stability.csv")
print("analysis done")
