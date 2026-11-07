"""Redraw Figs. 2 to 7 at print size (about 3.45 in wide) with 6 to 7 pt text.
Same data as before; only layout and font size change.  Usage: python -I make_print_figs.py <csv> <outdir> <figdir>"""
import sys, warnings
import numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn import metrics as M
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import shap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
csv, out, figdir = sys.argv[1], sys.argv[2], sys.argv[3]
plt.rcParams.update({"font.size": 6.5, "font.family": "DejaVu Sans", "axes.labelsize": 6.5, "axes.titlesize": 7,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.8, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2})
W = 3.45
raw, y = load(csv); init_categories(raw); prev = y.mean()
oof = pd.read_csv(f"{out}/cv_oof_predictions.csv")
o0 = oof[oof.rep == 0].pivot(index="idx", columns="model", values="prob").sort_index()
NAME = {"LR": "Logistic Regression", "RF": "Random Forest", "XGB": "XGBoost"}
SHORT = {"LR": "LR", "RF": "RF", "XGB": "XGBoost"}
sty = {"LR": ("-", "#1b1b1b"), "RF": ("--", "#555555"), "XGB": (":", "#0072B2")}
save = lambda f, name: f.savefig(f"{figdir}/{name}.png", dpi=300)

# ---- Fig 2: ROC and PR ----
fig, ax = plt.subplots(1, 2, figsize=(W, 1.6))
for m in ["LR", "RF", "XGB"]:
    ls, c = sty[m]
    fpr, tpr, _ = M.roc_curve(y, o0[m]); pr, rc, _ = M.precision_recall_curve(y, o0[m])
    ax[0].plot(fpr, tpr, ls, color=c, lw=1.2, label=f"{SHORT[m]} {M.roc_auc_score(y, o0[m]):.3f} / {M.average_precision_score(y, o0[m]):.3f}")
    ax[1].plot(rc, pr, ls, color=c, lw=1.2)
ax[0].plot([0, 1], [0, 1], color="#999999", lw=0.6); ax[1].axhline(prev, color="#999999", lw=0.6)
ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
ax[0].legend(title="ROC-AUC / AP", title_fontsize=5.4, fontsize=5.4, loc="lower right", frameon=True, borderpad=0.3, labelspacing=0.2, handlelength=1.8)
plt.tight_layout(pad=0.3); save(fig, "fig_roc_pr"); plt.close()

# ---- Fig 3: calibration ----
fig, ax = plt.subplots(figsize=(2.4, 2.0))
for m, ls, mk, c in [("XGB", "-", "o", "#1b1b1b"), ("XGB-sigmoid", "--", "s", "#0072B2"), ("XGB-isotonic", ":", "^", "#D55E00")]:
    pt, pp = calibration_curve(y, o0[m], n_bins=10, strategy="quantile")
    ax.plot(pp, pt, ls, marker=mk, ms=2.6, color=c, lw=1.0, label={"XGB": "XGBoost", "XGB-sigmoid": "XGBoost + Platt", "XGB-isotonic": "XGBoost + isotonic"}[m])
ax.plot([0, 1], [0, 1], color="#999999", lw=0.6, label="Perfect")
ax.set(xlabel="Mean predicted probability", ylabel="Observed attrition rate", xlim=(0, 0.8), ylim=(0, 0.8))
ax.legend(loc="upper left", frameon=True, borderpad=0.3, labelspacing=0.25)
plt.tight_layout(pad=0.3); save(fig, "fig_calibration"); plt.close()

# ---- Fig 4: SHAP beeswarm (same model and split as before) ----
Xa = encode(raw)
Xtr, Xte, ytr, yte = train_test_split(Xa, y, test_size=0.2, stratify=y, random_state=SEED)
xgb = XGBClassifier(n_estimators=400, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                    eval_metric="logloss", random_state=SEED, n_jobs=2).fit(Xtr, ytr)
sv = shap.TreeExplainer(xgb)(Xte)
gm = {}
for i, c in enumerate(Xa.columns):
    b = next((n for n in NOMINAL if c.startswith(n + "_")), c); gm.setdefault(b, []).append(i)
names = list(gm)
vals = np.column_stack([sv.values[:, ix].sum(axis=1) for ix in gm.values()])
data = np.column_stack([Xte.iloc[:, ix[0]].to_numpy() if len(ix) == 1 else np.full(len(Xte), np.nan) for ix in gm.values()])
E = shap.Explanation(values=vals, base_values=sv.base_values, data=data, feature_names=names)
plt.figure(figsize=(W, 2.35))
shap.plots.beeswarm(E, max_display=12, show=False, color=plt.get_cmap("viridis"), s=6)
f = plt.gcf()
for a in f.axes:
    a.tick_params(labelsize=6, length=2); a.xaxis.label.set_size(6.5); a.yaxis.label.set_size(6.5)
    for t in a.get_yticklabels() + a.get_xticklabels(): t.set_fontsize(6)
plt.gca().set_xlabel("SHAP value (log-odds of attrition)", fontsize=6.5)
f.set_size_inches(W, 2.35); plt.tight_layout(pad=0.3); save(f, "fig_shap_beeswarm"); plt.close()

# ---- Fig 5: local explanation ----
d = pd.read_csv(f"{out}/shap_local_example.csv"); d["a"] = d.shap_logodds.abs()
top = d.sort_values("a", ascending=False).head(8); rest = d.drop(top.index).shap_logodds.sum()
labs = [f"{r.feature} = {r.value}" for r in top.itertuples()] + [f"{len(d)-8} other features"]
v5 = list(top.shap_logodds) + [rest]
fig, ax = plt.subplots(figsize=(W, 1.78)); yy = np.arange(len(v5))[::-1]
ax.barh(yy, v5, color=["#333333" if v > 0 else "#ffffff" for v in v5], edgecolor="black", lw=0.5, height=0.7)
for y_, v in zip(yy, v5):
    ax.text(v + (0.04 if v > 0 else -0.04), y_, f"{v:+.2f}", va="center", ha="left" if v > 0 else "right", fontsize=5.5)
ax.set_yticks(yy); ax.set_yticklabels(labs, fontsize=6); ax.axvline(0, color="black", lw=0.6); ax.grid(axis="y", visible=False)
b = d.base.iloc[0]; fx = b + d.shap_logodds.sum()
ax.set_xlabel(f"SHAP value (log-odds)\nBase {b:.2f}, f(x) {fx:.2f}, P(leave) {d.prob.iloc[0]:.3f}", fontsize=6)
ax.set_xlim(min(v5) - 0.7, max(v5) + 0.7)
plt.tight_layout(pad=0.3); save(fig, "fig_shap_waterfall"); plt.close()

# ---- Fig 6: group fairness ----
g = pd.read_csv(f"{out}/table_group_fairness.csv"); g = g[g.model == "XGB"].set_index("group").loc[GROUPS]
fig, ax = plt.subplots(figsize=(W, 1.8)); xx = np.arange(6); w = 0.27
for j, (k, lab, h, c) in enumerate([("sel", "Selection rate", "", "#bbbbbb"), ("tpr", "TPR (recall)", "///", "#555555"), ("fpr", "FPR", "...", "#ffffff")]):
    ax.bar(xx + (j - 1) * w, g[k], w, yerr=[g[k] - g[f"{k}_lo"], g[f"{k}_hi"] - g[k]], capsize=1.2, color=c, edgecolor="black", hatch=h,
           lw=0.5, label=lab, error_kw=dict(lw=0.6, capthick=0.5))
ax.set_xticks(xx); ax.set_xticklabels([x.replace("-", "\n") for x in GROUPS], fontsize=5.8)
ax.set_ylabel("Rate"); ax.set_ylim(0, 1.12); ax.legend(ncol=3, loc="upper left", frameon=True, borderpad=0.3, columnspacing=0.8, handlelength=1.6)
plt.tight_layout(pad=0.3); save(fig, "fig_group_fairness"); plt.close()

# ---- Fig 7: flip tests ----
fl = pd.read_csv(f"{out}/table_flip_tests.csv").set_index("group").loc[GROUPS + ["All"]]
fig, ax = plt.subplots(figsize=(W, 1.8)); xx = np.arange(7); w = 0.27
for j, (k, lab, h, c) in enumerate([("attr_flip", "Attribute flip", "", "#bbbbbb"), ("mediator_flip", "+ income, level, years", "///", "#777777"), ("proxy_flip", "+ StockOptionLevel", "", "#222222")]):
    ax.bar(xx + (j - 1) * w, fl[k], w, yerr=[fl[k] - fl[f"{k}_lo"], fl[f"{k}_hi"] - fl[k]], capsize=1.2, color=c, edgecolor="black", hatch=h,
           lw=0.5, label=lab, error_kw=dict(lw=0.6, capthick=0.5))
ax.axhline(fl.loc["All", "seed_noise"], color="#D55E00", ls="--", lw=0.9, label="Seed noise")
ax.set_xticks(xx); ax.set_xticklabels([x.replace("-", "\n") for x in GROUPS] + ["All"], fontsize=5.8)
ax.set_ylabel("Mean |change| in P(leave)"); ax.set_ylim(0, 0.135)
ax.legend(ncol=2, loc="upper left", frameon=True, borderpad=0.3, columnspacing=0.8, handlelength=1.6)
plt.tight_layout(pad=0.3); save(fig, "fig_flip_tests"); plt.close()
print("figures written")
