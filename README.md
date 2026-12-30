# Code and results: responsible AI audit for employee attrition prediction

Anonymous code package for the double-blind review. Everything runs from the public IBM HR Analytics CSV.

## Run
`bash run_all.sh`. All seeds are fixed (42). Versions: Python 3.13, scikit-learn 1.9.1, xgboost 3.4.1, shap 0.54.1 (`requirements.txt`). Other versions can change small decimals.
Data: `data/WA_Fn-UseC_-HR-Employee.csv` (public IBM HR Analytics dataset, md5 ad8207459e5732574372cf8ff619883f).

## Colab notebook
`ICEEICT_attrition_full_notebook.ipynb` (in the main folder of this repository) holds the dataset, all scripts, the saved results used in the paper and the code to re-run and compare everything. Open it in Google Colab and choose Runtime > Run all. No upload is needed.

## Folders
- `code/`: original pipeline (unchanged by the revision).
  - `common.py`: preprocessing, ECE, F1 threshold, DeLong test.
  - `run_cv.py`: 5x5 repeated stratified CV, nested 3-fold tuning, thresholds, calibration, reweighing, group thresholds.
  - `side_analyses.py`: proxy test, mediator F-tests, SHAP.
  - `analyze.py`: tables, bootstrap intervals, flip tests, SHAP stability, figures. `fix_figs.py`: figure fixes.
  - `run_noSOL_and_checks.py`: model without Gender, MaritalStatus and StockOptionLevel, proxy checks, shuffled-label leak check.
  - `independent_audit.py`: re-checks the numbers printed in the paper without the analysis code.
  - `single_split_baseline.py`: Section IV-A single split. `make_tables.py`, `make_print_figs.py`: helper scripts for LaTeX tables and print-size figures (not part of `run_all.sh`; see the arguments at the top of each file).
- `extra_experiments/`: added for the revision. They read the saved CV predictions and do not change any original result.
  - `exp8_9.py`: Exp 8, paired bootstrap difference against plain XGBoost for every mitigation option (B = 1,000, seed 42, resampling inside groups; quality metrics fold by fold with the Nadeau and Bengio correction). Exp 9, Age audit (four bands: <30, 30-39, 40-49, 50+; two bands: <40, 40+; bands fixed before the results were seen).
  - `exp10.py`, `exp10_an.py`: Exp 10, sensitivity of the proxy-aware flip to the StockOptionLevel rule: A unchanged, B rule used in the paper, C drawn from the target marital group (10 draws), D changed only when Single is involved.
  - `xgb_vs_lr.py`: XGBoost minus LR difference with the corrected resampled t-test.
  - `compare.py`: compares a new run with `results_used_in_paper/`.
- `results_used_in_paper/`: result files behind the first version of the paper. `VERIFICATION_RERUN_LOG.txt`: log of its clean re-run.
- `results_extra/`: result files of the extra experiments (`exp8_gap_differences.csv`, `exp8_quality_differences.csv`, `exp9_age_groups.csv`, `exp9_age_gaps.csv`, `exp10_sol_sensitivity.csv`, `exp10_raw.npz`, `exp10.log`).

## Known limits
- Section IV-A uses label-encoded features and a default 100-tree Random Forest, as in the original single-split experiment, not the one-hot CV pipeline.
- The proxy AUCs in `independent_audit.py` use a different model (HistGradientBoosting) and are checked to a tolerance only.
- With newer xgboost (3.5.0) the flip tests differ slightly; use the pinned versions.
- The Platt and isotonic calibration rows can differ in the 3rd to 4th decimal between runs on different machines.
- Table V paired differences cover XGBoost and its mitigation options only (not LR and RF).
- The Age bands are the authors' choice and the gap changes with the number of bands.
