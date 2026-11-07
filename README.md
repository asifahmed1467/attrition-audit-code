# Code and results for the ICEEICT 2027 paper
"A Responsible AI Framework for Employee Attrition Prediction Using Explainable Machine Learning and Proxy-Aware Intersectional Fairness Auditing"

## Run
`bash run_all.sh` (about 30 to 40 minutes on 2 CPU cores). All seeds are fixed (42). Versions: Python 3.13, scikit-learn 1.9.1, xgboost 3.4.1, shap 0.54.1.
Data: `data/WA_Fn-UseC_-HR-Employee.csv` (public IBM HR Analytics dataset, md5 ad8207459e5732574372cf8ff619883f).

## Files
- code/common.py: preprocessing, ECE, F1 threshold, DeLong test.
- code/run_cv.py: 5x5 repeated stratified CV, nested 3-fold tuning, thresholds, calibration, reweighing, group thresholds. Writes cv_fold_metrics.csv and cv_oof_predictions.csv.
- code/side_analyses.py: proxy test, mediator F-tests, SHAP (seed-42 split for the beeswarm figure).
- code/analyze.py: tables, bootstrap intervals, flip tests, SHAP stability, figures.
- code/run_noSOL_and_checks.py: model without Gender, MaritalStatus and StockOptionLevel; paired bootstrap; proxy checks; shuffled-label leak check.
- code/independent_audit.py: re-checks the numbers printed in the paper. Uses only the raw CSV and the saved predictions, not the analysis code (176 checks).
- code/single_split_baseline.py: Section IV-A single split.
- code/make_tables.py, make_print_figs.py: LaTeX tables and print-size figures.
- results_used_in_paper/: the result files behind the paper. VERIFICATION_RERUN_LOG.txt: log of the clean re-run.

## What was checked (7 Nov 2026)
1. Clean re-run of the whole pipeline from the raw CSV: every result file matches the saved files (largest difference 3e-16). The LaTeX tables II, III and IV are identical when regenerated.
2. code/single_split_baseline.py reproduces the Section IV-A numbers.
3. independent_audit.py: 175 of 175 numeric checks pass, 0 mismatches (Tables II to V, group metrics, McNemar, DeLong, corrected t-tests, calibration, proxy AUCs). It was also run on deliberately corrupted data and flagged 33 mismatches, so it can fail.
4. Shuffled-label leak check: ROC-AUC 0.512 (XGBoost) and 0.485 (LR).

## Known limits (please read)
- Section IV-A (single split) uses label-encoded categorical features and a default 100-tree Random Forest, as in the authors' original experiment, not the one-hot pipeline used in the cross-validation. code/single_split_baseline.py reproduces accuracy 0.837, F1 0.200, ROC-AUC 0.789 exactly. (An earlier check with one-hot features gave F1 0.143; the difference is the encoding, and the paper now states it.)
- The proxy AUCs in the audit script use a different model (sklearn HistGradientBoosting) and are only checked to a tolerance; the exact values come from run_cv / side_analyses.
- The flip-test values (0.018, 0.062, ...) are reproduced by the clean re-run but not re-derived by an independent implementation.
- rerun_lr.py (an earlier attempt to re-run only Logistic Regression) never finished and is not included; it is not used by any number in the paper.
