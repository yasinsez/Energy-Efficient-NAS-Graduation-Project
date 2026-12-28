"""Chain test, per prompt (B=1, measured GPU joules, 612 prompts x 7 LLMs), always on UNSEEN datasets:
features -> output length -> energy.  energy = a + b*L_out + c*L_in fitted per LLM on training datasets."""
import json, os, warnings, numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor as GB
from sklearn.linear_model import LinearRegression
H=os.path.dirname(os.path.abspath(__file__)); d=pd.read_csv(f'{H}/../multi-model-bsc-benchmark/multi_model_per_prompt_b1.csv')
F=[c for c in d if c.startswith(('mf_','dec_','nv_'))]+['raw_prompt_tokens','chars_per_token','unique_token_ratio']; Fl=[c for c in F if not c.startswith('dec_')]
def gb(): return GB(loss='absolute_error',max_iter=150,learning_rate=.06,random_state=0)
def phys(L,I): return np.c_[L,I]
def run(m,g):
    g=g[g.gpu_energy_j>0].reset_index(drop=True); E=g.gpu_energy_j.values; Lo=g.output_tokens.values.astype(float); Li=g.prompt_tokens.values.astype(float)
    P={k:np.zeros(len(g)) for k in ('true_length','pred_length','pred_length_no_decider','direct_from_features','input_only','train_median')}; lp=np.zeros(len(g))
    for ds in g.dataset.unique():
        t=(g.dataset==ds).values; a=~t; w=1/E[a]          # weights: relative error
        f=LinearRegression().fit(phys(Lo,Li)[a],E[a],sample_weight=w**2)
        lo=np.exp(gb().fit(g.loc[a,F],np.log(Lo[a])).predict(g.loc[t,F])); ln=np.exp(gb().fit(g.loc[a,Fl],np.log(Lo[a])).predict(g.loc[t,Fl])); lp[t]=lo
        P['true_length'][t]=f.predict(phys(Lo[t],Li[t])); P['pred_length'][t]=f.predict(phys(lo,Li[t])); P['pred_length_no_decider'][t]=f.predict(phys(ln,Li[t]))
        P['direct_from_features'][t]=np.exp(gb().fit(g.loc[a,F],np.log(E[a])).predict(g.loc[t,F]))
        P['input_only'][t]=np.exp(gb().fit(np.log(Li[a])[:,None],np.log(E[a])).predict(np.log(Li[t])[:,None])); P['train_median'][t]=np.median(E[a])
    def sc(p):
        p=np.clip(p,1e-3,None); r=np.abs(p/E-1); per=pd.DataFrame(dict(d=g.dataset,e=E,p=p)).groupby('d').mean()
        return dict(median_ape=round(100*np.median(r),1),rho=round(float(spearmanr(p,E)[0]),3) if np.ptp(p)>0 else None,r2_log=round(float(1-((np.log(p)-np.log(E))**2).sum()/((np.log(E)-np.log(E).mean())**2).sum()),3),
          dataset_mean_ape=round(100*float(np.median(np.abs(per.p/per.e-1))),1),total_err=round(100*float(p.sum()/E.sum()-1),1))
    return m,dict(n=len(g),corr_len_energy=round(float(np.corrcoef(Lo,E)[0,1]),4),len_median_ape=round(100*float(np.median(np.abs(lp/Lo-1))),1),**{k:sc(p) for k,p in P.items()})
if __name__=='__main__':
    r=dict(Parallel(4)(delayed(run)(m,g) for m,g in d.groupby('model_label'))); json.dump(r,open(f'{H}/length_to_energy.json','w'),indent=1)
    for m,x in r.items():
        print(m,x['n'],'corr',x['corr_len_energy'],'len medAPE',x['len_median_ape']); [print('    ',k,v) for k,v in x.items() if isinstance(v,dict)]
