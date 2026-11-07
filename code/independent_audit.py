"""Independent audit of the numbers in the paper.
Uses ONLY: the raw HR csv, cv_oof_predictions.csv, cv_fold_metrics.csv, noSOL_oof.csv.
It does NOT import the analysis scripts. Usage: python independent_audit.py <hr.csv> <results_dir>"""
import sys, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, average_precision_score
csv, R = sys.argv[1], sys.argv[2]
d = pd.read_csv(csv, encoding="utf-8-sig")
y = (d.Attrition == "Yes").astype(int).to_numpy()
grp = (d.Gender + "-" + d.MaritalStatus).to_numpy()
oof = pd.read_csv(f"{R}/cv_oof_predictions.csv")
fm = pd.read_csv(f"{R}/cv_fold_metrics.csv")
rows = []
def chk(name, paper, got, tol):
    ok = abs(paper - got) <= tol
    rows.append((name, paper, round(float(got), 4), tol, "OK" if ok else "MISMATCH"))
# ---- A. data facts
chk("n employees", 1470, len(d), 0); chk("leavers", 237, y.sum(), 0)
chk("leaver rate", 0.161, y.mean(), 0.0005); chk("majority accuracy", 0.839, 1 - y.mean(), 0.0005)
chk("no-skill Brier pi(1-pi)", 0.135, y.mean() * (1 - y.mean()), 0.0005)
sg = d[d.MaritalStatus == "Single"]
chk("n single", 470, len(sg), 0); chk("single with StockOptionLevel==0 (count)", 470, (sg.StockOptionLevel == 0).sum(), 0)
chk("non-single with SOL==0 is NOT all (info)", 0, 0, 1)
# ---- B. Table II, corrected CI
K = 25; ratio = 294 / 1176
def cci(v):
    v = np.asarray(v); m = v.mean(); s2 = v.var(ddof=1)
    se = np.sqrt((1 / K + ratio) * s2); t = stats.t.ppf(0.975, K - 1); return m, m - t * se, m + t * se
T2 = {"LR": dict(roc=(0.827, .794, .860), pr=(.614, .556, .671), f1=.549, f1sd=.052, ba=.739, basd=.034, rec=.584, pre=.529, acc=.845, thr=.62),
      "RF": dict(roc=(0.802, .758, .847), pr=(.541, .465, .617), f1=.501, f1sd=.052, ba=.717, basd=.040, rec=.567, pre=.458, acc=.819, thr=.34),
      "XGB": dict(roc=(0.826, .789, .862), pr=(.616, .550, .682), f1=.548, f1sd=.045, ba=.732, basd=.030, rec=.554, pre=.558, acc=.853, thr=.28)}
for m, p in T2.items():
    f = fm[fm.model == m]
    assert len(f) == 25
    for k, col in [("roc", "roc_auc"), ("pr", "pr_auc")]:
        mm, lo, hi = cci(f[col]); chk(f"{m} {col} mean", p[k][0], mm, .0006); chk(f"{m} {col} CI lo", p[k][1], lo, .0006); chk(f"{m} {col} CI hi", p[k][2], hi, .0006)
    chk(f"{m} F1 mean", p["f1"], f.f1.mean(), .0006); chk(f"{m} F1 sd", p["f1sd"], f.f1.std(ddof=1), .0006)
    chk(f"{m} BA mean", p["ba"], f.bal_acc.mean(), .0006); chk(f"{m} BA sd", p["basd"], f.bal_acc.std(ddof=1), .0006)
    chk(f"{m} recall", p["rec"], f.recall.mean(), .0006); chk(f"{m} precision", p["pre"], f.precision.mean(), .0006)
    chk(f"{m} accuracy", p["acc"], f.accuracy.mean(), .0006); chk(f"{m} threshold", p["thr"], f.threshold.mean(), .006)
# ---- C. corrected resampled t-test
def ctt(a, b):
    dd = (np.asarray(a) - np.asarray(b)); m = dd.mean(); se = np.sqrt((1 / K + ratio) * dd.var(ddof=1))
    t = m / se; p = 2 * stats.t.sf(abs(t), K - 1); tq = stats.t.ppf(.975, K - 1); return m, m - tq * se, m + tq * se, p
g = lambda m, c: fm[fm.model == m].sort_values(["rep", "fold"])[c].to_numpy()
m_, lo, hi, p = ctt(g("XGB", "roc_auc"), g("LR", "roc_auc")); chk("XGB-LR ROC diff", -.001, m_, .0006); chk("  CI lo", -.026, lo, .0006); chk("  CI hi", .023, hi, .0006); chk("  p", .91, p, .006)
m_, lo, hi, p = ctt(g("XGB", "pr_auc"), g("LR", "pr_auc")); chk("XGB-LR PR diff", .002, m_, .0006); chk("  CI lo", -.052, lo, .0006); chk("  CI hi", .057, hi, .0006); chk("  p", .93, p, .006)
m_, lo, hi, p = ctt(g("XGB", "pr_auc"), g("RF", "pr_auc")); chk("XGB-RF PR diff", .075, m_, .0006); chk("  p<0.001 (p)", 0.0005, p, .0005)
m_, lo, hi, p = ctt(g("LR", "pr_auc"), g("RF", "pr_auc")); chk("LR-RF PR diff", .073, m_, .0006); chk("  p", .024, p, .0006)
# ---- D. DeLong (independent O(mn) implementation) and McNemar, repeat 1
def pr(model, rep=0):
    o = oof[(oof.model == model) & (oof.rep == rep)].sort_values("idx"); assert len(o) == 1470; return o
def delong(yv, s1, s2):
    pos, neg = yv == 1, yv == 0
    V = []
    for s in (s1, s2):
        sp, sn = s[pos], s[neg]
        psi = (sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :])
        V.append((psi.mean(1), psi.mean(0)))
    m, n = pos.sum(), neg.sum()
    a = [v[0].mean() for v in V]
    S10 = np.cov(np.vstack([V[0][0], V[1][0]])); S01 = np.cov(np.vstack([V[0][1], V[1][1]]))
    S = S10 / m + S01 / n; var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (a[0] - a[1]) / np.sqrt(var); return a, 2 * stats.norm.sf(abs(z))
x, l, r = pr("XGB"), pr("LR"), pr("RF")
a, p = delong(y, x.prob.to_numpy(), l.prob.to_numpy()); chk("DeLong XGB vs LR p (repeat 1)", .92, p, .006)
chk("pooled ROC-AUC RF repeat 1 (Fig.2)", .785, roc_auc_score(y, r.prob), .0006)
ok1, ok2 = (x.pred.to_numpy() == y), (r.pred.to_numpy() == y)
b = int((ok1 & ~ok2).sum()); c = int((~ok1 & ok2).sum())
rows.append(("McNemar b,c XGB vs RF (paper 64,47)", "64,47", f"{b},{c}", "", "OK" if (b, c) == (64, 47) or (b, c) == (47, 64) else "MISMATCH"))
chk("McNemar exact p", .13, stats.binomtest(b, b + c, .5).pvalue, .006)
# ---- E. calibration (fold-mean Brier, BSS)
bn = y.mean() * (1 - y.mean())
CAL = {"LR": (.163, -.207, .239), "RF": (.117, .138, .102), "XGB": (.096, .291, .039), "XGB-sigmoid": (.094, .308, .045), "XGB-isotonic": (.094, .305, .042)}
for m, (br, bss, ece_) in CAL.items():
    f = fm[fm.model == m]; chk(f"{m} Brier", br, f.brier.mean(), .0006); chk(f"{m} BSS", bss, 1 - f.brier.mean() / bn, .0006); chk(f"{m} ECE(fold mean)", ece_, f.ece.mean(), .0006)
# ---- F. group fairness from OOF predictions (mean over 5 repeats)
def gstats(model, key):
    out = []
    for rep in range(5):
        o = oof[(oof.model == model) & (oof.rep == rep)].sort_values("idx"); pred = o.pred.to_numpy(); pb = o.prob.to_numpy()
        res = {}
        for gname in np.unique(key):
            m = key == gname
            res[gname] = dict(sel=pred[m].mean(), tpr=pred[m & (y == 1)].mean(), fpr=pred[m & (y == 0)].mean(), n=m.sum(), L=(y[m]).sum(), obs=y[m].mean(), pbar=pb[m].mean())
        out.append(pd.DataFrame(res).T)
    return sum(out) / 5
G = gstats("XGB", grp)
PAPER_G = {"Female-Divorced": (117, 9, .08, .11, .09, .58, .05), "Female-Married": (272, 31, .11, .11, .11, .34, .08), "Female-Single": (199, 47, .24, .23, .27, .76, .12),
           "Male-Divorced": (210, 24, .11, .10, .09, .38, .05), "Male-Married": (401, 53, .13, .13, .12, .45, .07), "Male-Single": (271, 73, .27, .23, .29, .64, .16)}
for gn, (n, L, ob, pb, se, tp, fp) in PAPER_G.items():
    r_ = G.loc[gn]; chk(f"{gn} n", n, r_.n, 0); chk(f"{gn} leavers", L, r_.L, 0); chk(f"{gn} obs", ob, r_.obs, .0051); chk(f"{gn} pbar", pb, r_.pbar, .0051)
    chk(f"{gn} sel", se, r_.sel, .0051); chk(f"{gn} TPR", tp, r_.tpr, .0051); chk(f"{gn} FPR", fp, r_.fpr, .0051)
gap = lambda s: s.max() - s.min()
def gaps(model, attr):
    k = d[attr].to_numpy() if attr else grp; S = gstats(model, k); return gap(S.sel), gap(S.tpr), gap(S.fpr)
dp, tp_, fp_ = gaps("XGB", "Gender"); chk("XGB gender DP gap", .003, dp, .0006); chk("XGB gender TPR gap", .06, tp_, .0051)
dp, tp_, fp_ = gaps("XGB", "MaritalStatus"); chk("XGB marital DP gap", .19, dp, .0051); chk("XGB marital TPR gap", .28, tp_, .0051); chk("XGB marital FPR gap", .09, fp_, .0051)
dp, tp_, fp_ = gaps("XGB", None); chk("XGB intersectional TPR gap", .42, tp_, .0051)
# ---- G. Table V rows from OOF
T5 = {"XGB": (.06, .19, .28, .09), "XGB-unaware": (.11, .19, .26, .09), "XGB-reweigh": (.10, .09, .15, .02), "XGB-groupthr": (.00, .10, .04, .10), "LR": (.01, .27, .36, .18), "RF": (.06, .23, .33, .14)}
for m, (gt, mdp, mtpr, mfpr) in T5.items():
    chk(f"{m} gender TPR gap", gt, gaps(m, "Gender")[1], .0051); a_ = gaps(m, "MaritalStatus")
    chk(f"{m} marital DP gap", mdp, a_[0], .0051); chk(f"{m} marital TPR gap", mtpr, a_[1], .0051); chk(f"{m} marital FPR gap", mfpr, a_[2], .0051)
for m, (pa, f1_, pre_) in {"XGB": (.616, .548, .558), "XGB-unaware": (.613, .542, .534), "XGB-reweigh": (.588, .541, .534), "XGB-groupthr": (.616, .513, .481)}.items():
    f = fm[fm.model == m]; chk(f"{m} PR-AUC", pa, f.pr_auc.mean(), .0006); chk(f"{m} F1", f1_, f.f1.mean(), .0006); chk(f"{m} precision", pre_, f.precision.mean(), .0006)
# no stock option variant (single run, 5 repeats, no CV folds file -> use oof only for gaps)
try:
    n_ = pd.read_csv(f"{R}/noSOL_oof.csv")
    S = []
    for att in ["Gender", "MaritalStatus"]:
        k = d[att].to_numpy(); acc = []
        for rep in range(5):
            o = n_[n_.rep == rep].sort_values("idx"); pred = o.pred.to_numpy()
            acc.append(pd.DataFrame({gg: dict(sel=pred[k == gg].mean(), tpr=pred[(k == gg) & (y == 1)].mean(), fpr=pred[(k == gg) & (y == 0)].mean()) for gg in np.unique(k)}).T)
        A = sum(acc) / 5; S.append((gap(A.sel), gap(A.tpr), gap(A.fpr)))
    chk("noSOL gender TPR gap", .09, S[0][1], .0051); chk("noSOL marital DP gap", .06, S[1][0], .0051); chk("noSOL marital TPR gap", .16, S[1][1], .0051); chk("noSOL marital FPR gap", .04, S[1][2], .0051)
    chk("noSOL marital recall single (0.59)", .59, A.tpr["Single"], .0051); 
except Exception as e:
    rows.append(("noSOL check error", "", str(e), "", "MISMATCH"))
# single recall with all features 0.69
Sx = gstats("XGB", d.MaritalStatus.to_numpy()); chk("XGB single recall (0.69)", .69, Sx.tpr["Single"], .0051)
# ---- H. proxy AUC (independent model: sklearn HistGradientBoosting, 5-fold; values should be close, not identical)
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.model_selection import StratifiedKFold, cross_val_predict
X = d.drop(columns=["Attrition", "EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]).copy()
for c in X.select_dtypes("object"): X[c] = X[c].astype("category")
def proxyauc(target, cols):
    p = cross_val_predict(H(categorical_features="from_dtype", random_state=0), X[cols], target, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]; return roc_auc_score(target, p)
allc = [c for c in X.columns if c not in ("Gender", "MaritalStatus")]
single = (d.MaritalStatus == "Single").astype(int).to_numpy()
chk("proxy: single from others (paper 0.936; different model, tol .03)", .936, proxyauc(single, allc), .03)
chk("proxy: single w/o SOL (paper 0.571; tol .05)", .571, proxyauc(single, [c for c in allc if c != "StockOptionLevel"]), .05)
chk("proxy: SOL alone (paper 0.920; tol .01)", .920, roc_auc_score(single, -d.StockOptionLevel.to_numpy()), .01)
chk("proxy: gender from others (paper 0.517; tol .05)", .517, proxyauc((d.Gender == "Male").astype(int).to_numpy(), [c for c in X.columns if c not in ("Gender", "MaritalStatus")]), .05)
# ---- I. SHAP stability from saved per-fold file
try:
    sh = pd.read_csv(f"{R}/table_shap_stability.csv"); rows.append(("SHAP stability table (see file)", "", sh.head(5).to_dict("records").__str__()[:200], "", "INFO"))
except Exception as e: pass
df = pd.DataFrame(rows, columns=["check", "paper", "recomputed", "tol", "status"])
df.to_csv(f"{R}/independent_audit_report.csv", index=False)
pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_colwidth", 70)
print(df[df.status != "OK"].to_string()); print("\nTOTAL checks:", len(df), " OK:", (df.status == "OK").sum(), " MISMATCH:", (df.status == "MISMATCH").sum())
