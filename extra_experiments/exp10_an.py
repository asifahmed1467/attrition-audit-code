import sys, os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,ROOT+"/code"); OUT=ROOT+"/results_extra"; RES=sys.argv[1] if len(sys.argv)>1 else "results_rerun"
import numpy as np, pandas as pd
from common import *
P=ROOT+"/"
raw,y=load(P+"data/WA_Fn-UseC_-HR-Employee.csv"); N=len(y); grp=group_labels(raw)
gi_own=np.array([GROUPS.index(g) for g in grp])
Z=np.load(OUT+"/exp10_raw.npz"); F=np.load(P+RES+"/flips.npz")
rng=np.random.default_rng(SEED)
def maf(arr):
    own=arr[:,np.arange(N),gi_own]; d=np.abs(arr-own[:,:,None])
    mask=np.ones((N,6),bool); mask[np.arange(N),gi_own]=False
    return (d*mask[None]).sum(axis=2).mean(axis=0)/5
def maf_d(d):   # d already |delta| (R,N,6), own column is 0
    mask=np.ones((N,6),bool); mask[np.arange(N),gi_own]=False
    return (d*mask[None]).sum(axis=2).mean(axis=0)/5
def bm(v,B=2000):
    b=[rng.choice(v,len(v)).mean() for _ in range(B)]; return v.mean(),np.percentile(b,2.5),np.percentile(b,97.5)
# reproduction check against saved flips
print("max |pB - saved proxy flips|:",np.abs(Z["pB"]-F["flip_prx"]).max())
print("max |pA - saved mediator flips|:",np.abs(Z["pA"]-F["flip_med"]).max())
thr=Z["thr_map"]; p_own=Z["p_own"]
def dec_rate(arr):
    own=arr[:,np.arange(N),gi_own]>=thr
    ch=((arr>=thr[:,:,None])!=own[:,:,None]).any(axis=2); return ch.mean()
dA=maf(Z["pA"]); dB=maf(Z["pB"]); dC=maf_d(Z["dC"]); dD=maf_d(Z["dD"])
mask=np.ones((N,6),bool); mask[np.arange(N),gi_own]=False
# decision change C, D: any group changes (per-draw average of per-group indicator is not the 'any' rule; use upper-bound via max over groups of draw-average)
decC=(Z["decC"]*mask[None]).max(axis=2).mean(); decD=(Z["decD"]*mask[None]).max(axis=2).mean()
rows=[]
for nm,v,dr in [("A: SOL unchanged (mediator-aware)",dA,dec_rate(Z["pA"])),("B: paper rule (SOL=0 for Single, else linear shift)",dB,dec_rate(Z["pB"])),
                ("C: SOL sampled from target marital group",dC,decC),("D: SOL changed only when Single is involved",dD,decD)]:
    m,lo,hi=bm(v); rows.append(dict(rule=nm,mean_change=m,lo=lo,hi=hi,decision_change=dr))
    # by origin: Single vs non-Single
    for lab,ix in [("own Single",grp_ix:=np.where(raw.MaritalStatus=="Single")[0]),("own non-Single",np.where(raw.MaritalStatus!="Single")[0])]:
        rows[-1][lab]=v[ix].mean()
seed=np.abs(F["p_seed"]-pd.read_csv(P+RES+"/cv_oof_predictions.csv").query("model=='XGB'").pivot(index="rep",columns="idx",values="prob").to_numpy()).mean()
df=pd.DataFrame(rows); df["ratio_to_seed_noise"]=df.mean_change/seed; df["seed_noise"]=seed
pd.set_option("display.width",250); print(df.round(4).to_string()); df.to_csv(OUT+"/exp10_sol_sensitivity.csv",index=False)
