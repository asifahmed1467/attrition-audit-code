#!/usr/bin/env bash
# Re-run everything from the raw CSV. About 30 to 40 minutes on 2 CPU cores.
# Tested with Python 3.13, scikit-learn 1.9.1, xgboost 3.4.1, shap 0.54.1 (see requirements.txt).
set -e
cd "$(dirname "$0")/code"
CSV=../data/WA_Fn-UseC_-HR-Employee.csv ; OUT=../results_rerun ; mkdir -p $OUT
python run_cv.py $CSV $OUT                # main 5x5 CV, all models and mitigation options
python side_analyses.py $CSV $OUT         # proxy test, mediators, SHAP
python analyze.py $CSV $OUT               # tables, bootstrap CIs, flip tests, figures
python fix_figs.py $OUT
python run_noSOL_and_checks.py $CSV $OUT  # no-StockOptionLevel model, proxy checks, shuffled-label leak check
python independent_audit.py $CSV $OUT     # re-checks the numbers printed in the paper (does not reuse the analysis code)
python single_split_baseline.py $CSV      # Section IV-A single split
