"""Offline check on existing thesis CSVs: (A) how well can output length be predicted before execution,
(B) how model-specific is it. Value for config choice: stage1_value.py."""
import json, os, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor as GB
from sklearn.model_selection import KFold, LeaveOneGroupOut
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'); out={}
d=pd.read_csv(f'{R}/multi-model-bsc-benchmark/multi_model_per_prompt_batched.csv')
b=lambda x: np.digitize(x,[100,350])          # DynamoLLM output buckets: S<100, M<350, L>=350
feat=[c for c in d if c.startswith(('mf_','dec_','nv_'))]+['raw_prompt_tokens','chars_per_token','unique_token_ratio']
nodec=[c for c in feat if not c.startswith('dec_')]
def within(g,p): return float(np.nanmean([spearmanr(x.output_tokens,x[p])[0] for _,x in g.groupby('dataset')]))
def met(g,p): 
    return dict(bucket_acc=float((b(g.output_tokens)==b(g[p])).mean()), mae=float((g.output_tokens-g[p]).abs().mean()),
      rho=float(spearmanr(g.output_tokens,g[p])[0]), rho_within=within(g,p))
A={}
for m,g in d.groupby('model_label'):
    g=g.reset_index(drop=True).copy(); y=np.log(g.output_tokens.clip(lower=1)); r={}
    r['n']=len(g); r['share_ge_512']=float((g.output_tokens>=512).mean()); r['bucket_share']=np.bincount(b(g.output_tokens),minlength=3).__truediv__(len(g)).round(3).tolist()
    r['majority_bucket_acc']=max(r['bucket_share'])
    r['decider_zeroshot']=met(g,'decider_pred_out_arith')
    for nm,F in (('gbm_all',feat),('gbm_no_decider',nodec)):
        for cv,sp in (('lodo',LeaveOneGroupOut().split(g,y,g.dataset)),('random5',KFold(5,shuffle=True,random_state=42).split(g))):
            p=np.zeros(len(g))
            for a,t in sp: p[t]=GB(loss='absolute_error',max_iter=200,learning_rate=.05,random_state=0).fit(g.loc[a,F],y[a]).predict(g.loc[t,F])
            g['p']=np.exp(p); r[f'{nm}_{cv}']=met(g,'p')
    # knows the dataset (5-fold median): what a mere task label gives
    p=np.zeros(len(g))
    for a,t in KFold(5,shuffle=True,random_state=42).split(g): p[t]=g.loc[t,'dataset'].map(g.loc[a].groupby('dataset').output_tokens.median())
    g['p']=p; r['dataset_median']=met(g,'p'); A[m]=r
out['A']=A
w=d.pivot_table(index=['dataset','item_id'],columns='model_label',values='output_tokens').dropna(); ms=list(w)
rho=w.corr('spearman').values; iu=np.triu_indices(len(ms),1)
ag=[(b(w[i])==b(w[j])).mean() for k,i in enumerate(ms) for j in ms[k+1:]]
q='Qwen3-14B'
out['B']=dict(n=len(w),spearman_pairs=[float(rho[iu].min()),float(np.median(rho[iu])),float(rho[iu].max())],bucket_agree_pairs=[float(min(ag)),float(np.median(ag)),float(max(ag))])
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'results.json'),'w'),indent=1)
for m,r in A.items(): print(m,r['bucket_share'],'ge512',round(r['share_ge_512'],3)); [print('   ',k,{a:round(c,3) for a,c in v.items()}) for k,v in r.items() if isinstance(v,dict)]
print(json.dumps({k:out[k] for k in ('B',)},indent=1))
