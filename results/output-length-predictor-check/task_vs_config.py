"""Task main effect vs task x config interaction in Stage 1, and robustness of the per-dataset-oracle saving."""
import json, os, numpy as np, pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); rng=np.random.default_rng(0)
a=pd.read_csv(f'{H}/../stage1-qwen3-14b-knobs/stage1_master_table.csv'); a=a[a.status=='ok']
s=a[(a.rep_id==1)&(a.eval_split=='train_lodo')]
common=None; out={}
def grid(e,q=None):
    M=s.pivot_table(index='config_id',columns='dataset',values=e)
    M=M.dropna(axis=1,thresh=90).dropna(); return M
kn=s.drop_duplicates('config_id').set_index('config_id')
def saves(M):
    X=M.values; L=np.log(X); st=X[np.exp(0*X[:,:1])[:,0]>0]
    base=X/X.min(0)                          # regret of each config on each task (1 = task's best)
    i=np.log(base).mean(1).argmin()          # best single config, scale-free
    lodo=[X[np.log(base[:,np.arange(X.shape[1])!=k]).mean(1).argmin(),k] for k in range(X.shape[1])]
    return dict(n_cfg=len(X),best_static=M.index[i],saving_vs_static_pct=round(100*(1-np.exp(-np.log(base[i]).mean())),1),
      per_task_saving_pct={c:round(100*(1-1/v),1) for c,v in zip(M.columns,base[i])},
      saving_sum_joules_pct=round(100*(1-X.min(0).sum()/X.sum(1).min()),1),
      saving_vs_lodo_static_pct=round(100*(1-np.exp(np.log(X.min(0)/np.array(lodo)).mean())),1))
for e in ('q14_j_per_req','q14_mj_per_out_tok'):
    M=grid(e); L=np.log(M.values); g=L.mean(); t=L.mean(0)-g; c=L.mean(1)-g; r=L-g-t-c[:,None]
    ss=np.array([len(L)*(t**2).sum(),L.shape[1]*(c**2).sum(),(r**2).sum()]); sh=ss/ss.sum()
    o=dict(datasets=list(M),var_share=dict(zip(('task','config','task_x_config'),sh.round(3).tolist())),
      task_spread_x=round(float(np.exp(t.max()-t.min())),1),config_spread_x=round(float(np.exp(c.max()-c.min())),1))
    R=M.rank().corr().values; iu=np.triu_indices(len(R),1); o['config_rank_corr_between_tasks']=[round(float(f(R[iu])),2) for f in (np.min,np.median,np.max)]
    o['all_knobs']=saves(M)
    # noise: if every task shared the SAME config ranking (no interaction), how much would the oracle still "save" from 1.9% CV?
    add=g+t+c[:,None]; v=[]
    for _ in range(500):
        X=np.exp(add+rng.normal(0,.019,L.shape)); b=X/X.min(0); i=np.log(b).mean(1).argmin(); v.append(100*(1-np.exp(-np.log(b[i]).mean())))
    o['saving_from_noise_only_pct']=round(float(np.mean(v)),1)
    for nm,m in dict(no_quant=(kn.quantization.isna()|(kn.quantization=='none')),fp8=(kn.quantization=='fp8'),spec_none=(kn.speculative_method.isna()|(kn.speculative_method=='none')),batch32=(kn.max_num_seqs==32)).items():
        S=saves(M[M.index.isin(kn.index[m])]); o['only_'+nm]={k:S[k] for k in ('n_cfg','saving_vs_static_pct')}
    ks=['attention_backend','compilation_mode','cudagraph_mode','quantization','kv_cache_dtype','enable_prefix_caching','chunked_prefill_budget','max_num_seqs','block_size','gpu_memory_utilization','speculative_method']
    o['winner_knobs']={d:{k:str(kn.loc[M[d].idxmin(),k]) for k in ('quantization','kv_cache_dtype','max_num_seqs','speculative_method','enable_prefix_caching')} for d in M}
    out[e]=o
json.dump(out,open(f'{H}/task_vs_config.json','w'),indent=1); print(json.dumps(out,indent=0))
