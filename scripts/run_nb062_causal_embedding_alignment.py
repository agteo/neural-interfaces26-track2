"""NB-062: causal embedding-mean alignment for the NB-054 temporal encoder."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'scripts'))
from run_nb040_robust_session_reference_cv import DEV,cell_mean
from run_nb053_temporal_covariance_pilot import covariance_prob,load_joined
from run_nb054_multiscale_temporal_cv import MultiScaleTemporalNet
COV_CACHE=ROOT/'tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz'; RAW_CACHE=ROOT/'tracks/bci_decoding/outputs/NB-053/raw_dev.npz'; OUT=ROOT/'tracks/bci_decoding/outputs/NB-062'

def train_predict(x,y,s,q,seed):
 torch.manual_seed(seed);np.random.seed(seed);dev=torch.device(DEV);m=MultiScaleTemporalNet(x.shape[1]).to(dev);v,c=np.unique(s,return_counts=True);w=np.array([len(s)/(len(v)*dict(zip(v,c))[z]) for z in s],np.float32);dl=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y.astype(np.int64)),torch.from_numpy(w)),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed));o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=3e-3);m.train()
 for _ in range(45):
  for xb,yb,wb in dl:
   loss=(nn.functional.cross_entropy(m(xb.to(dev)),yb.to(dev),reduction='none')*wb.to(dev)).mean();o.zero_grad();loss.backward();o.step()
 m.eval();e=[]
 with torch.no_grad():
  for i in range(0,len(q),128):
   xb=torch.from_numpy(q[i:i+128]).to(dev);xb=xb-xb.mean(-1,keepdim=True);xb=xb/xb.std(-1,keepdim=True).clamp_min(1e-6);e.append(m.mixer(torch.cat([branch(xb) for branch in m.branches],1)).squeeze(-1).cpu().numpy())
 return m.cpu(),np.concatenate(e)

def align(emb,stream,source_mean):
 out=np.empty_like(emb)
 for st in np.unique(stream):
  ix=np.flatnonzero(stream==st);run=np.zeros(emb.shape[1])
  for t,j in enumerate(ix,1): run+=emb[j];out[j]=emb[j]-(run/(30+t)+source_mean*30/(30+t)-source_mean)
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--subjects',default='0');a=p.parse_args();d,raw=load_joined(COV_CACHE,RAW_CACHE);subs=np.unique(d['subject']) if a.subjects=='all' else [int(x) for x in a.subjects.split(',')];OUT.mkdir(parents=True,exist_ok=True)
 for s in subs:
  tr,he=d['subject']!=s,d['subject']==s;cov=covariance_prob(d,tr,he);model,src=train_predict(raw[tr],d['y'][tr],d['subject'][tr],raw[tr],6200+s);_,target=train_predict(raw[tr],d['y'][tr],d['subject'][tr],raw[he],6200+s);head=model.head;logits=lambda e: head(torch.from_numpy(e).float()).detach().numpy();prob=lambda z: np.exp(z-z.max(1,keepdims=True))/np.exp(z-z.max(1,keepdims=True)).sum(1,keepdims=True);base=.65*cov+.35*prob(logits(target));adapt=.65*cov+.35*prob(logits(align(target,d['stream'][he],src.mean(0))));rows=[]
  for n,q in {'nb054_matched':base,'embedding_align':adapt}.items():
   pr=q.argmax(1);rows.append(dict(variant=n,heldout_subject=s,cell_mean=cell_mean(d['y'][he],pr,d['stream'][he],d['context'][he]),balanced_accuracy=balanced_accuracy_score(d['y'][he],pr)))
  pd.DataFrame(rows).to_csv(OUT/f'subject_{s}.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
