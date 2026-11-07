"""Proxy test, mediator dependence, SHAP global/local plots on the seed-42 split.
Usage: python -I side_analyses.py <csv> <outdir>"""
import sys, warnings
import numpy as np, pandas as pd
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import statsmodels.formula.api as smf
import shap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans"})
csv, out = sys.argv[1], sys.argv[2]
raw, y = load(csv)
init_categories(raw)
Xu = encode(raw, unaware=True)
g = group_labels(raw)

# 1. Proxy test: can the other features predict the sensitive attributes?
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
mdl = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, eval_metric="logloss", random_state=SEED, n_jobs=2)
rows = []
targets = {"Gender (Male vs Female)": (raw.Gender == "Male").astype(int).to_numpy(),
           "Marital (Single vs other)": (raw.MaritalStatus == "Single").astype(int).to_numpy(),
           "Marital (Married vs other)": (raw.MaritalStatus == "Married").astype(int).to_numpy(),
           "Marital (Divorced vs other)": (raw.MaritalStatus == "Divorced").astype(int).to_numpy()}
for name, t in targets.items():
    p = cross_val_predict(mdl, Xu, t, cv=cv, method="predict_proba")[:, 1]
    rows.append(dict(target=name, auc=roc_auc_score(t, p)))
# which feature drives the Single proxy?
tS = targets["Marital (Single vs other)"]
fitS = mdl.fit(Xu, tS)
imp = pd.Series(fitS.feature_importances_, index=Xu.columns).sort_values(ascending=False)
pd.DataFrame(rows).to_csv(f"{out}/proxy_test.csv", index=False)
imp.head(5).to_csv(f"{out}/proxy_single_top_features.csv")
print(pd.DataFrame(rows)); print(imp.head(5))
print(pd.crosstab(raw.MaritalStatus, raw.StockOptionLevel))

# 2. Mediator dependence on gender and marital status (OLS, full data)
d = raw.copy(); d["logInc"] = np.log(d.MonthlyIncome)
mrows = []
for m in ["logInc", "TotalWorkingYears", "JobLevel"]:
    full = smf.ols(f"{m} ~ C(Gender)*C(MaritalStatus) + Age + Education", d).fit()
    red = smf.ols(f"{m} ~ Age + Education", d).fit()
    f = full.compare_f_test(red)
    mrows.append(dict(mediator=m, r2_full=full.rsquared, r2_without_sensitive=red.rsquared,
                      F=f[0], p_value=f[1], coef_male=full.params.get("C(Gender)[T.Male]"),
                      p_male=full.pvalues.get("C(Gender)[T.Male]")))
pd.DataFrame(mrows).to_csv(f"{out}/mediator_dependence.csv", index=False)
print(pd.DataFrame(mrows))
print(d.groupby("Gender")[["MonthlyIncome", "TotalWorkingYears", "JobLevel"]].mean())

# 3. SHAP on the original seed-42 80/20 split (one fixed XGB config)
X = encode(raw)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
xgb = XGBClassifier(n_estimators=400, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                    eval_metric="logloss", random_state=SEED, n_jobs=2).fit(Xtr, ytr)
p = xgb.predict_proba(Xte)[:, 1]
print("seed-42 split XGB AUC", roc_auc_score(yte, p))
ex = shap.TreeExplainer(xgb)
sv = ex(Xte)
# collapse one-hot SHAP into original features
groupsmap = {}
for c in X.columns:
    b = next((n for n in NOMINAL if c.startswith(n + "_")), c)
    groupsmap.setdefault(b, []).append(list(X.columns).index(c))
names = list(groupsmap)
vals = np.column_stack([sv.values[:, ix].sum(axis=1) for ix in groupsmap.values()])
data_disp = np.column_stack([Xte.iloc[:, ix[0]].to_numpy() if len(ix) == 1 else np.full(len(Xte), np.nan)
                             for ix in groupsmap.values()])
E = shap.Explanation(values=vals, base_values=sv.base_values, data=data_disp, feature_names=names)
plt.figure()
shap.plots.beeswarm(E, max_display=12, show=False, color=plt.get_cmap("viridis"))
plt.xlabel("SHAP value (log-odds of attrition)")
plt.gcf().set_size_inches(6.5, 5); plt.tight_layout()
plt.savefig(f"{out}/fig_shap_beeswarm.png", dpi=300); plt.close()
# local explanation for the highest-risk test employee
i = int(np.argmax(p))
rawte = raw.iloc[Xte.index]
disp = np.array([str(rawte.iloc[i][n]) for n in names], dtype=object)
Ei = shap.Explanation(values=vals[i], base_values=sv.base_values[i], data=disp, feature_names=names)
plt.rcParams.update({"font.size": 9})
plt.figure()
shap.plots.waterfall(Ei, max_display=9, show=False)
plt.gcf().set_size_inches(8, 4.6)
for t in plt.gca().texts:
    t.set_fontsize(8)
plt.xlabel("SHAP value (log-odds of attrition)"); plt.tight_layout()
plt.savefig(f"{out}/fig_shap_waterfall.png", dpi=300); plt.close()
pd.DataFrame({"feature": names, "shap_logodds": vals[i], "value": disp}).assign(
    base=sv.base_values[i], prob=p[i], actual=yte[i]).to_csv(f"{out}/shap_local_example.csv", index=False)
print("local example prob", p[i], "actual", yte[i], "base", sv.base_values[i])
