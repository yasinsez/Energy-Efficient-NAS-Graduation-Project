"""Model-agnostic output-length prediction. Every test cell hides one dataset; 'agnostic' also hides the target LLM.
Error = median |predicted/true - 1| over prompts. calib_K: agnostic + one scale factor from K prompts (training datasets only) run on the target LLM."""
import os; os.environ['OMP_NUM_THREADS']='1'
import json, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor as GB
H=os.path.dirname(os.path.abspath(__file__)); d=pd.read_csv(f'{H}/../multi-model-bsc-benchmark/multi_model_per_prompt_batched.csv')
ix=['dataset','item_id']; Y=np.log(d.pivot_table(index=ix,columns='model_label',values='output_tokens').clip(lower=1)); assert Y.notna().all().all()
F=[c for c in d if c.startswith(('mf_','dec_','nv_'))]+['raw_prompt_tokens','chars_per_token','unique_token_ratio']
X=d.drop_duplicates(ix).set_index(ix)[F].reindex(Y.index).values; ds=Y.index.get_level_values(0).values; M=list(Y); KS=(10,20,50,100)
def cell(m,k):
    te=ds==k; tr=~te; y=Y[m].values; o=Y.drop(columns=m).mean(axis=1).values
    f=lambda t: GB(loss='absolute_error',max_iter=100,learning_rate=.08,random_state=0).fit(X[tr],t[tr])
    a=f(o); pa,ptr=a.predict(X[te]),a.predict(X[tr]); ps=f(y).predict(X[te]); r=y[tr]-ptr; rng=np.random.default_rng(0)
    e=lambda p: np.abs(np.exp(p-y[te])-1)
    q={'model_specific':e(ps),'agnostic':e(pa),'train_median_of_target_llm':e(np.full(te.sum(),np.median(y[tr]))),
       'other_llms_true_length':e(o[te]),'other_llms_true_length_rescaled':e(o[te]+np.median((y-o)[tr]))}
    for K in KS: q[f'calib_{K}']=np.mean([e(pa+np.median(rng.choice(r,K,replace=False))) for _ in range(30)],axis=0)
    return pd.DataFrame(q).assign(model=m,dataset=k)
R=pd.concat(Parallel(6)(delayed(cell)(m,k) for m in M for k in np.unique(ds)))
t=(100*R.drop(columns='dataset').groupby('model').median()).round(1); t.loc['MEDIAN_LLM']=t.median().round(1)
va=Y.values-Y.values.mean(); tot=(va**2).sum(); p=Y.mean(axis=1).values-Y.values.mean(); mm=Y.mean().values-Y.values.mean()
s={'prompt':7*(p**2).sum()/tot,'llm':len(Y)*(mm**2).sum()/tot}; s['prompt_x_llm']=1-sum(s.values())
out=dict(error_pct=t.to_dict('index'),variance_share_log_length={k:round(float(v),3) for k,v in s.items()},median_len=np.exp(Y.median()).round().to_dict(),
 truncated_pct=(100*d.assign(t=d.finish_reason=='length').groupby('model_label').t.mean()).round(1).to_dict(), max_len=d.groupby('model_label').output_tokens.max().to_dict())
json.dump(out,open(f'{H}/model_agnostic.json','w'),indent=1); print(t.T.to_string()); print({k:v for k,v in out.items() if k!='error_pct'})
