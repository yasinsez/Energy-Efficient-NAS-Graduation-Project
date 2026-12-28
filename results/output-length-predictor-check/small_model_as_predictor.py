"""(1) Can a small LLM's own full answer length predict a bigger LLM's length on unseen datasets? (2) n-gram speculation effect in Stage 1."""
import json, os, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as GB
H=os.path.dirname(os.path.abspath(__file__)); d=pd.read_csv(f'{H}/../multi-model-bsc-benchmark/multi_model_per_prompt_b1.csv')
w=d.pivot_table(index=['dataset','item_id'],columns='model_label',values='output_tokens'); e=d.pivot_table(index=['dataset','item_id'],columns='model_label',values='gpu_energy_j')
F=[c for c in d if c.startswith(('mf_','dec_','nv_'))]+['raw_prompt_tokens','chars_per_token','unique_token_ratio']
X=d[d.model_label=='Qwen3-14B'].set_index(['dataset','item_id'])[F].reindex(w.index); ds=w.index.get_level_values(0).values; out={'length':{}}
def lodo(A,y):
    p=np.zeros(len(y))
    for k in np.unique(ds): t=ds==k; p[t]=GB(loss='absolute_error',max_iter=100,learning_rate=.08,random_state=0).fit(A[~t],y[~t]).predict(A[t])
    return round(100*float(np.median(np.abs(np.exp(p-y)-1))),1)
for T in ('Qwen3-14B','Qwen2.5-72B-Instruct'):
    y=np.log(w[T].values); r={'current_features':lodo(X.values,y)}
    for s in ('gemma-2-2b-it','Llama-3.2-3B-Instruct'):
        l=np.log(w[s].values)[:,None]; r[s]=dict(spearman=round(float(w[T].corr(w[s],'spearman')),2),its_length_only=lodo(l,y),its_length_plus_features=lodo(np.c_[X.values,l],y),energy_of_small_run_pct_of_big=round(100*float((e[s].sum()/e[T].sum())),1))
    out['length'][T]=r
s=pd.read_csv(f'{H}/../stage1-qwen3-14b-knobs/stage1_master_table.csv',keep_default_na=False); s=s[(s.rep_id.astype(str)=='1')&(s.eval_split=='train_lodo')]
s['v']=s.q14_mj_per_out_tok.astype(float); p=s.pivot_table(index='dataset',columns='config_id',values='v'); out['ngram_vs_default_energy_ratio']=(p['s1_cfg_019']/p['s1_cfg_001']).round(3).to_dict()
json.dump(out,open(f'{H}/small_model_as_predictor.json','w'),indent=1); print(json.dumps(out,indent=1))
