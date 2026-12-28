"""What is PERFECT output-length knowledge worth for choosing a Stage-1 config? (9 train datasets x full config grid)
Policies pick one config per group in-sample, so savings are upper bounds. Control: random groupings of equal sizes."""
import json, os, numpy as np, pandas as pd
H=os.path.dirname(os.path.abspath(__file__))
s=pd.read_csv(f'{H}/../stage1-qwen3-14b-knobs/stage1_master_table.csv')
s=s[(s.rep_id==1)&(s.eval_split=='train_lodo')&(s.status=='ok')]
ds9=['nq_open','qmsum_shared_prefix','gsm8k','humaneval','hendrycks_math','alpaca','cnn_dailymail','mmlu','longbench_v2']
s=s[s.dataset.isin(ds9)]
ol=s.groupby('dataset').q14_out_tok_mean.mean(); il=s.groupby('dataset').q14_in_tok_mean.mean()
ob=pd.Series(np.digitize(ol,[100,350]),ol.index); ib=pd.Series(np.digitize(il,[256,1024]),il.index)
rng=np.random.default_rng(0); out={'mean_out':ol.round(0).to_dict(),'mean_in':il.round(0).to_dict(),'out_bucket':ob.to_dict(),'in_bucket':ib.to_dict()}
for e in ('q14_mj_per_out_tok','q14_j_per_req'):
  for guard in (None,.02):
    M=s.pivot_table(index='config_id',columns='dataset',values=e)[ol.index].dropna()
    acc=s.pivot_table(index='config_id',columns='dataset',values='q14_acc_delta_vs_bf16').reindex(M.index)[ol.index]
    N=(M/M.loc['s1_cfg_001']).values
    if guard: N=np.where(acc.values<-guard,np.inf,N)
    def pol(l):
        l=np.asarray(l); t=0
        for k in np.unique(l):
            X=N[:,l==k]; t+=X[X.mean(1).argmin()].sum()
        return t/N.shape[1]
    f=lambda l:dict(rel_energy=round(pol(l),4),random_same_sizes=round(float(np.mean([pol(rng.permutation(np.asarray(l))) for _ in range(500)])),4))
    r=dict(n_cfg=len(M),static=round(pol(np.zeros(9)),4),out_bucket=f(ob),in_bucket=f(ib),in_x_out=f(ib*3+ob),oracle_per_dataset=round(float(N.min(0).mean()),4))
    out[f'{e}|acc_guard={guard}']=r; print(e,guard,json.dumps(r))
print(out['out_bucket'],out['in_bucket'])
json.dump(out,open(f'{H}/stage1_value.json','w'),indent=1)
