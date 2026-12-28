"""Stage 1 (Qwen3-14B), held-out dataset: predict J/request and pick a config with a surrogate(knobs + task descriptors)."""
import json, os, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor as GB, ExtraTreesRegressor as ET
H=os.path.dirname(os.path.abspath(__file__)); a=pd.read_csv(f'{H}/../stage1-qwen3-14b-knobs/stage1_master_table.csv',keep_default_na=False)
a=a[(a.status=='ok')&(a.rep_id.astype(str)=='1')].copy(); a['E']=a.q14_j_per_req.astype(float)
ks=['attention_backend','compilation_mode','cudagraph_mode','quantization','kv_cache_dtype','enable_prefix_caching','chunked_prefill_budget','max_num_seqs','block_size','gpu_memory_utilization','speculative_method']
K=pd.get_dummies(a[ks].astype(str)).astype(float); K['seqs']=np.log2(a.max_num_seqs.astype(float))
for c in ('q14_in_tok_mean','q14_out_tok_mean','mf_zlib_compression_ratio_mean','dec4b_pred_tok_mean','dec4b_reasoning_complexity_mean','dec4b_exactness_sensitivity_mean','dec4b_long_context_dependency_mean','deb_comp_reasoning_mean','deb_task_code_generation_mean'): a[c]=pd.to_numeric(a[c])
lin=np.log(a.groupby('dataset').q14_in_tok_mean.transform('median')).values; lout=np.log(a.groupby('dataset').q14_out_tok_mean.transform('median')).values
tf=a.groupby('dataset')[['mf_zlib_compression_ratio_mean','dec4b_reasoning_complexity_mean','dec4b_exactness_sensitivity_mean','dec4b_long_context_dependency_mean','deb_comp_reasoning_mean','deb_task_code_generation_mean']].transform('median').values
ldec=np.log(a.groupby('dataset').dec4b_pred_tok_mean.transform('median')).values
S={'knobs_only':K.values,'knobs+input_len':np.c_[K,lin],'knobs+in+task_scores(no length)':np.c_[K,lin,tf],'knobs+in+decider_length':np.c_[K,lin,ldec],'knobs+in+true_output_len':np.c_[K,lin,lout]}
y=np.log(a.E.values); ds=a.dataset.values; tr9=a[a.eval_split=='train_lodo'].dataset.unique(); D=np.unique(ds)
ybase={d:0 for d in D}
def fit(X,tr,kind,te,off):  # off: subtract log length so the model learns J per output token, when length is given
    m=ET(300,min_samples_leaf=2,random_state=0,n_jobs=1) if kind=='trees' else GB(max_iter=250,learning_rate=.06,random_state=0)
    o=off if off is not None else np.zeros(len(y)); return m.fit(X[tr],y[tr]-o[tr]).predict(X[te])+o[te]
def job(n,kind,d):
    te=ds==d; off={'knobs+in+true_output_len':lout,'knobs+in+decider_length':None}.get(n); return n,kind,d,np.where(te)[0],fit(S[n],~te,kind,te,off)
if __name__=='__main__':
    R=Parallel(4)(delayed(job)(n,k,d) for n in S for k in ('trees','gbm') for d in D); out={}
    for n in S:
      for k in ('trees','gbm'):
        ape=[];rg={}
        for nn,kk,d,i,p in R:
            if (nn,kk)!=(n,k): continue
            ape.append(np.median(np.abs(np.exp(p-y[i])-1)))
            if d in tr9:
                e=np.exp(y[i]); rg[d]=100*(e[p.argmin()]/e.min()-1)
        out[f'{n}|{k}']=dict(energy_median_ape_unseen_dataset=round(100*float(np.mean(ape)),1),pick_regret_mean_pct=round(float(np.mean(list(rg.values()))),1),pick_regret={q:round(v,1) for q,v in rg.items()})
    M=a[a.dataset.isin(tr9)].pivot_table(index='config_id',columns='dataset',values='E').dropna(); b=M/M.min(); lo={d:100*(b.loc[np.log(b.drop(columns=d)).mean(axis=1).idxmin(),d]-1) for d in M}
    out['baseline: best average config of other 8 datasets']=dict(pick_regret_mean_pct=round(float(np.mean(list(lo.values()))),1),pick_regret={q:round(v,1) for q,v in lo.items()})
    df=a[a.config_id=='s1_cfg_001'].set_index('dataset').E; out['default config regret_mean_pct']=round(float(np.mean([100*(df[d]/M[d].min()-1) for d in M])),1)
    # share of between-dataset J/request variation explained by length alone
    dm=a[a.dataset.isin(tr9)].groupby('dataset').agg(E=('E',lambda x:np.exp(np.log(x).mean())),o=('q14_out_tok_mean','mean'),i=('q14_in_tok_mean','mean')); out['dataset_means']=dm.round(1).to_dict('index')
    json.dump(out,open(f'{H}/surrogate_stage1.json','w'),indent=1); [print(k,v) for k,v in out.items()]
