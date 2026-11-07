"""Single-split baseline (Section IV-A), as in the original experiment:
categorical features label-encoded, constant and ID columns dropped, default Random Forest (100 trees, seed 42),
one stratified 80/20 split (seed 42), threshold 0.5. Usage: python single_split_baseline.py <hr.csv>
Expected: 294 test employees, 47 leavers, majority-class accuracy 0.840, RF accuracy 0.837, F1 0.200, ROC-AUC 0.789."""
import sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
d = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
y = (d.Attrition == "Yes").astype(int).to_numpy()
X = d.drop(columns=["Attrition", "EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]).copy()
for c in X.select_dtypes(exclude="number"): X[c] = LabelEncoder().fit_transform(X[c])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
rf = RandomForestClassifier(random_state=42, n_jobs=1).fit(Xtr, ytr)
p = rf.predict_proba(Xte)[:, 1]; pr = (p >= .5).astype(int)
print("test employees", len(yte), "leavers", int(yte.sum()), "majority-class accuracy %.3f" % (1 - yte.mean()))
print("RF accuracy %.3f  F1 %.3f  ROC-AUC %.3f" % (accuracy_score(yte, pr), f1_score(yte, pr), roc_auc_score(yte, p)))
