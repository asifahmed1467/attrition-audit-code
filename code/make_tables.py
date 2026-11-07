"""Emit LaTeX table bodies from result CSVs. Usage: python -I make_tables.py <outdir> <tabledir>"""
import sys, os, pandas as pd
out, td = sys.argv[1], sys.argv[2]
os.makedirs(td, exist_ok=True)
f2 = lambda v: f"{v:.2f}"
f3 = lambda v: f"{v:.3f}"
ci = lambda lo, hi, f=f3: f"[{f(lo)}, {f(hi)}]"
NAME = {"LR": "Logistic Regression", "RF": "Random Forest", "XGB": "XGBoost"}

# Table: performance
p = pd.read_csv(f"{out}/table_performance_cv.csv").set_index("model")
rows = []
for m in ["LR", "RF", "XGB"]:
    r = p.loc[m]
    rows.append(f"{NAME[m]} & {f3(r.roc_auc_mean)} {ci(r.roc_auc_lo, r.roc_auc_hi)} & {f3(r.pr_auc_mean)} {ci(r.pr_auc_lo, r.pr_auc_hi)} \\\\")
open(f"{td}/perf_rank.tex", "w").write("\n".join(rows) + "\n")
rows = []
for m in ["LR", "RF", "XGB"]:
    r = p.loc[m]
    rows.append(f"{ {'LR':'LR','RF':'RF','XGB':'XGBoost'}[m]} & {f3(r.f1_mean)}$\\pm${f3(r.f1_sd)} & {f3(r.bal_acc_mean)}$\\pm${f3(r.bal_acc_sd)} & "
                f"{f3(r.recall_mean)} & {f3(r.precision_mean)} & {f3(r.accuracy_mean)} & {f2(r.threshold_mean)} \\\\")
open(f"{td}/perf_thr.tex", "w").write("\n".join(rows) + "\n")

# Table: calibration
c = pd.read_csv(f"{out}/table_calibration.csv").set_index("model")
lab = {"LR": "LR (class-weighted)", "RF": "RF (class-weighted)", "XGB": "XGBoost", "XGB-sigmoid": "XGBoost + Platt",
       "XGB-isotonic": "XGBoost + isotonic"}
rows = []
for m in lab:
    r = c.loc[m]
    rows.append(f"{lab[m]} & {f3(r.brier_mean)} & {f3(r.bss_mean)} {ci(r.bss_lo, r.bss_hi, f2)} & {f3(r.ece_mean)} \\\\")
open(f"{td}/calib.tex", "w").write("\n".join(rows).replace(" -0.", " $-$0.").replace("[-0.", "[$-$0.").replace(", -0.", ", $-$0.") + "\n")

# Table: group fairness (XGB)
g = pd.read_csv(f"{out}/table_group_fairness.csv")
g = g[g.model == "XGB"].set_index("group")
rows = []
for grp in ["Female-Divorced", "Female-Married", "Female-Single", "Male-Divorced", "Male-Married", "Male-Single"]:
    r = g.loc[grp]
    rows.append(f"{grp} & {int(r.n)} & {int(r.leavers)} & {f2(r.obs_rate)} & {f2(r.mean_prob)} & {f2(r.sel)} & "
                f"{f2(r.tpr)} {ci(r.tpr_lo, r.tpr_hi, f2)} & {f2(r.fpr)} \\\\")
open(f"{td}/groups.tex", "w").write("\n".join(rows) + "\n")

# Table: mitigation / awareness
s = pd.read_csv(f"{out}/table_fairness_summary.csv")
lab2 = {"XGB": "XGBoost (all features)", "XGB-unaware": "No gender/marital input", "XGB-reweigh": "Reweighing",
        "XGB-groupthr": "Group thresholds", "LR": "Logistic Regression", "RF": "Random Forest"}
rows = []
for m in lab2:
    gm = s[(s.model == m) & (s.level == "Gender")].iloc[0]
    mm = s[(s.model == m) & (s.level == "MaritalStatus")].iloc[0]
    r = p.loc[m]
    rows.append(f"{lab2[m]} & {f3(r.pr_auc_mean)} & {f3(r.f1_mean)} & {f3(r.precision_mean)} & {f2(gm.tpr_diff)} & "
                f"{f2(mm.dp_diff)} & {f2(mm.tpr_diff)} {ci(mm.tpr_diff_lo, mm.tpr_diff_hi, f2)} & {f2(mm.fpr_diff)} \\\\")
open(f"{td}/mitig.tex", "w").write("\n".join(rows) + "\n")
print(open(f"{td}/perf_rank.tex").read(), open(f"{td}/perf_thr.tex").read(), open(f"{td}/calib.tex").read(),
      open(f"{td}/groups.tex").read(), open(f"{td}/mitig.tex").read(), sep="\n")
