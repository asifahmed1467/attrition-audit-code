import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
out=sys.argv[1]
plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans","axes.grid":True,"grid.alpha":0.3})
# 1. local explanation (grayscale)
d=pd.read_csv(f"{out}/shap_local_example.csv"); d["a"]=d.shap_logodds.abs()
top=d.sort_values("a",ascending=False).head(8); rest=d.drop(top.index).shap_logodds.sum()
labs=[f"{r.feature} = {r.value}" for r in top.itertuples()]+[f"{len(d)-8} other features"]
vals=list(top.shap_logodds)+[rest]
fig,ax=plt.subplots(figsize=(4.2,3.2))
yy=np.arange(len(vals))[::-1]
ax.barh(yy,vals,color=["#333333" if v>0 else "#ffffff" for v in vals],edgecolor="black",hatch=None,lw=0.7)
for y_,v in zip(yy,vals): ax.text(v+(0.04 if v>0 else -0.04),y_,f"{v:+.2f}",va="center",ha="left" if v>0 else "right",fontsize=7.5)
ax.set_yticks(yy); ax.set_yticklabels(labs,fontsize=7.5); ax.axvline(0,color="black",lw=0.8)
b=d.base.iloc[0]; fx=b+d.shap_logodds.sum()
ax.set_xlabel(f"SHAP value (log-odds)\nbase = {b:.2f}, f(x) = {fx:.2f}, P(leave) = {d.prob.iloc[0]:.3f}",fontsize=7.5)
ax.set_xlim(min(vals)-0.6,max(vals)+0.6)
plt.tight_layout(); plt.savefig(f"{out}/fig_shap_waterfall.png",dpi=300); plt.close()
# 2. trade-off
perf=pd.read_csv(f"{out}/table_performance_cv.csv").set_index("model"); fs=pd.read_csv(f"{out}/table_fairness_summary.csv")
lab={"XGB":"XGB","XGB-unaware":"XGB, unaware","XGB-reweigh":"XGB + reweighing","XGB-groupthr":"XGB + group thr.","LR":"LR","RF":"RF"}
off={"XGB":(5,4),"XGB-unaware":(-10,-12),"XGB-reweigh":(-30,-13),"XGB-groupthr":(5,4),"LR":(-6,-12),"RF":(-14,6)}
mk={"XGB":"o","XGB-unaware":"s","XGB-reweigh":"^","XGB-groupthr":"D","LR":"v","RF":"P"}
fig,ax=plt.subplots(figsize=(3.5,2.8))
for m in mk:
    e=fs[(fs.model==m)&(fs.level=="MaritalStatus")].tpr_diff.iloc[0]; f1=perf.loc[m,"f1_mean"]
    ax.scatter(e,f1,marker=mk[m],s=36,color="black",facecolor="white" if m in("LR","RF") else "black",zorder=3)
    ax.annotate(lab[m],(e,f1),fontsize=7,xytext=off[m],textcoords="offset points")
ax.set(xlabel="TPR gap across marital status (lower is fairer)",ylabel="Mean F1 (5x5 CV)",xlim=(0,0.42),ylim=(0.495,0.56))
plt.tight_layout(); plt.savefig(f"{out}/fig_tradeoff.png",dpi=300); plt.close()
