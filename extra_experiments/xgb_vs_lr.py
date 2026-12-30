"""Makes xgb_vs_lr_difference.csv (XGBoost minus LR, corrected resampled t-test) from the fold metrics."""
import os, sys, numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); RES = sys.argv[1] if len(sys.argv) > 1 else "results_rerun"
fm = pd.read_csv(f"{ROOT}/{RES}/cv_fold_metrics.csv"); N = 1470; K = 25; NTE = N / 5; NTR = N * 4 / 5; t = stats.t.ppf(0.975, K - 1); rows = []
for met in ["roc_auc", "pr_auc"]:
    a = fm[fm.model == "XGB"].sort_values(["rep", "fold"])[met].to_numpy(); b = fm[fm.model == "LR"].sort_values(["rep", "fold"])[met].to_numpy()
    d = a - b; se = np.sqrt((1 / K + NTE / NTR) * d.var(ddof=1))
    rows.append(dict(metric=met, mean_diff_XGB_minus_LR=d.mean(), ci_lo=d.mean() - t * se, ci_hi=d.mean() + t * se, p=2 * stats.t.sf(abs(d.mean() / se), K - 1)))
out = pd.DataFrame(rows); print(out.round(4)); out.to_csv(f"{ROOT}/{RES}/xgb_vs_lr_difference.csv", index=False)
