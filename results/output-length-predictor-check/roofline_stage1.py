"""Stage 1 sweep (Qwen3-14B, one H100): roofline energy model in place of tree models, tested on unseen workloads.
For each engine configuration: J/request = a*prefill_time + b*decode_time (roofline times per request), a,b >= 0,
fitted on the other workloads measured with that configuration (relative least squares), then applied to the left-out workload.
Lengths are workload means, so this is a workload-level test. Energy = median over repeats."""
import json, os, itertools, numpy as np, pandas as pd
from scipy.optimize import nnls
H=os.path.dirname(os.path.abspath(__file__)); d=pd.read_csv(f'{H}/../stage1-qwen3-14b-knobs/stage1_master_table.csv',keep_default_na=False)
d=d[d.status=='ok']
num=['q14_j_per_req','q14_in_tok_mean','q14_out_tok_mean','dec4b_pred_tok_mean','max_num_seqs']
for c in num: d[c]=pd.to_numeric(d[c])
g=d.groupby(['config_id','dataset']).agg(E=('q14_j_per_req','median'),I=('q14_in_tok_mean','median'),O=('q14_out_tok_mean','median'),P=('dec4b_pred_tok_mean','median'),B=('max_num_seqs','first'),q=('quantization','first'),kv=('kv_cache_dtype','first'),split=('eval_split','first')).reset_index()
FP,BW,TDP=989.5e12,3.07e12,700.; N,Lay,hid,kh,hd=14.77e9,40,5120,8,128
def times(I,O,B,q,kv):
    B=np.minimum(B,100.); f8=q.astype(str).str.lower().str.contains('fp8').values; k8=kv.astype(str).str.lower().str.contains('fp8').values
    W=N*np.where(f8,1.,2.); F=FP*np.where(f8,2.,1.); k=2*Lay*kh*hd*np.where(k8,1.,2.); h=I+(O-1)/2
    pre=np.maximum((2*N*I+4*Lay*I**2*hid)/F,(W/B+I*k)/BW); dec=O*np.maximum((2*N+4*Lay*h*hid)/F,(W/B+h*k)/BW); return pre,dec
DS=sorted(g.dataset.unique()); main=sorted(g[g.split=='train_lodo'].dataset.unique()); sh='qmsum_shared_prefix'
true=g.groupby('dataset').O.median(); pd_=g.groupby('dataset').P.median()
def length(kind,ds):
    if kind=='true': return g.O.values.astype(float)
    o=[x for x in DS if x!=ds]
    if kind=='decider':   # log-linear correction of Decider's estimate, fitted on the other workloads
        c=np.polyfit(np.log(pd_[o]),np.log(true[o]),1); return np.exp(np.polyval(c,np.log(g.P.values.astype(float))))
    m=float(np.exp(np.log(true[o]).mean())); return np.where(g.dataset==ds,m,g.O).astype(float)
def fit(X,y): w=1/y; return nnls(X*w[:,None],np.ones(len(y)))[0]
def predict(kind,ds,ncal=None,cal=None):
    te=(g.dataset==ds).values; O=length(kind,ds); O=np.where(te,O,g.O)   # calibration always uses measured lengths
    X=np.stack(times(g.I.values,O,g.B.values,g.q,g.kv),1); out={}
    for i in np.where(te)[0]:
        tr=(g.config_id==g.config_id[i])&~te&g.dataset.isin(cal if cal is not None else DS); tr=tr.values
        if not tr.any(): continue
        out[i]=float(X[i]@fit(X[tr],g.E.values[tr]))
    return out
res={}
for kind in ('none','decider','true'):
    e={};rg={}
    for ds in DS:
        p=predict(kind,ds); i=np.array(list(p)); v=np.array(list(p.values())); y=g.E.values[i]; e[ds]=100*float(np.median(np.abs(v/y-1)))
        if ds in main: rg[ds]=100*float(y[v.argmin()]/y.min()-1)
    res[kind]=dict(median_error_mean_over_workloads=np.mean(list(e.values())),per_workload=e,without_shared=np.mean([v for k,v in e.items() if k!=sh]),pick_extra=np.mean(list(rg.values())),pick_extra_without_shared=np.mean([v for k,v in rg.items() if k!=sh]))
p,dc=times(g.I.values,g.O.values,g.B.values,g.q,g.kv); r=(p+dc)*TDP; res['uncalibrated_true_length_error']=float(np.mean([100*np.median(np.abs(r[g.dataset==x]/g.E[g.dataset==x]-1)) for x in DS]))
# how many calibration workloads does one new configuration need? (true length, every combination)
res['calibration_size']={}
for n in (2,3,5):
    er=[]
    for ds in main:
        for c in itertools.islice(itertools.combinations([m for m in main if m!=ds],n),0,None,1 if n==2 else 3):
            P=predict('true',ds,cal=list(c)); i=list(P); er.append(np.median(np.abs(np.array(list(P.values()))/g.E.values[i]-1)))
    res['calibration_size'][n]=100*float(np.mean(er))
R=lambda x:{k:R(v) for k,v in x.items()} if isinstance(x,dict) else round(float(x),1)
res=R(res); json.dump(res,open(f'{H}/roofline_stage1.json','w'),indent=1); print(json.dumps(res,indent=1))
