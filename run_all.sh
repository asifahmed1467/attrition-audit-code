#!/usr/bin/env bash
# Re-run everything from the raw CSV: the original pipeline first, then the extra experiments added for the revision.
# About 30 to 40 minutes for part 1 and about 25 to 40 minutes for Exp 10 on 2 CPU cores.
# Tested with Python 3.13, scikit-learn 1.9.1, xgboost 3.4.1, shap 0.54.1 (see requirements.txt).
# Other versions can change small decimals (for example the Platt and isotonic rows, or the flip tests).
set -e
cd "$(dirname "$0")/code"
CSV=../data/WA_Fn-UseC_-HR-Employee.csv ; OUT=../results_rerun ; mkdir -p $OUT
# ---- Part 1: original pipeline (all numbers of the first submitted version)
python run_cv.py $CSV $OUT                # main 5x5 CV, all models and mitigation options
python side_analyses.py $CSV $OUT         # proxy test, mediators, SHAP
python analyze.py $CSV $OUT               # tables, bootstrap CIs, flip tests, figures
python fix_figs.py $OUT
python run_noSOL_and_checks.py $CSV $OUT  # no-StockOptionLevel model, proxy checks, shuffled-label leak check
python independent_audit.py $CSV $OUT     # re-checks the numbers printed in the paper (does not reuse the analysis code)
python single_split_baseline.py $CSV      # Section IV-A single split
# ---- Part 2: extra experiments (they only read part 1 results; part 1 files are not changed)
cd ../extra_experiments
python xgb_vs_lr.py results_rerun         # XGBoost minus LR difference (Section IV-B)
python exp8_9.py results_rerun            # Exp 8 paired bootstrap for every option, Exp 9 Age audit
python exp10.py > ../results_extra/exp10.log 2>&1   # Exp 10 StockOptionLevel rule sensitivity (slow, retrains XGBoost)
python exp10_an.py results_rerun          # summary of Exp 10
python compare.py results_rerun           # compares re-run files and figures with results_used_in_paper
