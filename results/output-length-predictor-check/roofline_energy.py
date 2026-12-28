"""Imai-style roofline: energy from KNOWN output length, checked against measured H100 joules (7 LLMs, 612 prompts each, B=1)
and against the batched (B=32) dataset runs. Architecture constants are from the public model configs.
raw   = no fitting: roofline time x 700 W TDP
power = roofline time x the LLM's median measured power (no time calibration)
calib = energy ~ a*t_prefill + b*t_decode + c, fitted on other datasets (leave-one-dataset-out)"""
import json, os, numpy as np, pandas as pd
H=os.path.dirname(os.path.abspath(__file__)); R=f'{H}/../multi-model-bsc-benchmark'
FP,BW,TDP=989.5e12,3.07e12,700.
# params(B), layers, hidden, kv_heads, head_dim
A={'gemma-2-2b-it':(2.61,26,2304,4,256),'Llama-3.2-3B-Instruct':(3.21,28,3072,8,128),'Mistral-7B-Instruct-v0.3':(7.25,32,4096,8,128),'Qwen3-14B':(14.77,40,5120,8,128),'Qwen2.5-72B-Instruct':(72.7,80,8192,8,128)}
def t(m,I,O,B,tp):
    N,L,d,k,hd=A[m]; N=N*1e9; W=2*N; kv=2*L*k*hd*2; F,bw=FP*tp,BW*tp; h=I+(O-1)/2
    pre=np.maximum((2*N*B*I+4*L*B*I**2*d)/F,(W+B*I*kv)/bw); dec=O*np.maximum((2*N*B+4*L*B*h*d)/F,(W+B*h*kv)/bw); return pre,dec
def ape(p,e): return round(100*float(np.median(np.abs(p/e-1))),1)
def r2(p,e): p=np.clip(p,1e-6,None); return round(float(1-((np.log(p)-np.log(e))**2).sum()/((np.log(e)-np.log(e).mean())**2).sum()),3)
b1=pd.read_csv(f'{R}/multi_model_per_prompt_b1.csv'); out={'per_prompt_b1':{},'batched_b32_per_dataset':{}}
for m in A:
    g=b1[(b1.model_label==m)&(b1.gpu_energy_j>0)]; tp=int(g.tp_size.iloc[0]); E=g.gpu_energy_j.values; I,O=g.prompt_tokens.values.astype(float),g.output_tokens.values.astype(float)
    pre,dec=t(m,I,O,1,tp); T=g.total_latency_ms.values/1e3; ca=np.zeros(len(g)); X=np.c_[pre,dec,np.ones(len(g))]
    for ds in g.dataset.unique():
        te=(g.dataset==ds).values; w=1/E[~te]; c=np.linalg.lstsq(X[~te]*w[:,None],E[~te]*w,rcond=None)[0]; ca[te]=X[te]@c
    raw=(pre+dec)*TDP*tp; pw=(pre+dec)*np.median(g.gpu_avg_power_w)
    out['per_prompt_b1'][m]=dict(n=len(g),tp=tp,measured_over_roofline_time=round(float(np.median(T/(pre+dec))),2),raw_ape=ape(raw,E),power_ape=ape(pw,E),calib_ape=ape(ca,E),calib_r2_log=r2(ca,E))
s=pd.read_csv(f'{R}/multi_model_per_dataset_batched.csv'); s=s[s.batch_size==32]
for m in A:
    g=s[s.model_label==m]; tp=int(g.tp_size.iloc[0]); I,O,E=g.mean_input_tokens.values,g.mean_output_tokens.values,g.gpu_j_per_request.values
    pre,dec=t(m,I,O,32,tp); X=np.c_[pre,dec]/32; ca=np.zeros(len(g)); po=np.zeros(len(g))
    for i in range(len(g)):
        k=np.arange(len(g))!=i; w=1/E[k]; ca[i]=X[i]@np.linalg.lstsq(X[k]*w[:,None],E[k]*w,rcond=None)[0]
        Z=np.c_[I,O]; po[i]=Z[i]@np.linalg.lstsq(Z[k]*w[:,None],E[k]*w,rcond=None)[0]
    out['batched_b32_per_dataset'][m]=dict(n_datasets=len(g),raw_ape=ape((pre+dec)*TDP*tp/32,E),calib_ape=ape(ca,E),calib_r2_log=r2(ca,E),plain_linear_in_tokens_ape=ape(po,E))
json.dump(out,open(f'{H}/roofline_energy.json','w'),indent=1)
for k,v in out.items(): print(k); print(pd.DataFrame(v).T.to_string())
