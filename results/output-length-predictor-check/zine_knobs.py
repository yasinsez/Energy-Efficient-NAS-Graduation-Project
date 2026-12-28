"""Variance shares using only one-factor configs that vary Zine et al.'s knobs (attention, prefix caching, chunked prefill)."""
import json, os, numpy as np, pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); a=pd.read_csv(f'{H}/../stage1-qwen3-14b-knobs/stage1_master_table.csv',keep_default_na=False)
a=a[(a.status=='ok')&(a.rep_id.astype(str)=='1')&(a.eval_split=='train_lodo')]
ks=['attention_backend','compilation_mode','cudagraph_mode','quantization','kv_cache_dtype','enable_prefix_caching','chunked_prefill_budget','max_num_seqs','block_size','gpu_memory_utilization','speculative_method']
k=a.drop_duplicates('config_id').set_index('config_id')[ks].astype(str); base=k.loc['s1_cfg_001']; diff=k.ne(base)
z=['attention_backend','enable_prefix_caching','chunked_prefill_budget']
zin=k.index[~diff[[c for c in ks if c not in z]].any(axis=1)]; out={}
for nm,ids in (('zine_3_knobs',zin),('all_11_knobs',k.index)):
  for e in ('q14_j_per_req','q14_mj_per_out_tok'):
    for drop in (False,True):
      M=a[a.config_id.isin(ids)&~(drop&(a.dataset=='nq_open'))].assign(v=lambda x:x[e].astype(float)).pivot_table(index='config_id',columns='dataset',values='v').dropna()
      L=np.log(M.values); g=L.mean(); t=L.mean(0)-g; c=L.mean(1)-g; r=L-g-t-c[:,None]
      s=np.array([len(L)*(t**2).sum(),L.shape[1]*(c**2).sum(),(r**2).sum()]); out[f'{nm}|{e}|drop_nq_open={drop}']=dict(configs=len(M),**dict(zip(('task','config','task_x_config'),(s/s.sum()).round(3).tolist())))
print(k.loc[zin,z]); print(json.dumps(out,indent=1)); json.dump(out,open(f'{H}/zine_knobs.json','w'),indent=1)
