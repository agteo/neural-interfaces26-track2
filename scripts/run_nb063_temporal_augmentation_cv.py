"""NB-063: augmentation screen for the validated multiscale temporal encoder."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import balanced_accuracy_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from run_nb040_robust_session_reference_cv import DEV,cell_mean
from run_nb053_temporal_covariance_pilot import covariance_prob,load_joined
from run_nb054_multiscale_temporal_cv import MultiScaleTemporalNet
COV=ROOT/'tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz';RAW=ROOT/'tracks/bci_decoding/outputs/NB-053/raw_dev.npz';OUT=ROOT/'tracks/bci_decoding/outputs/NB-063'
def prob(x,y,s,q,seed):
 torch.manual_seed(seed);np.random.seed(seed);dev=torch.device(DEV);m=MultiScaleTemporalNet(x.shape[1]).to(dev);v,c=np.unique(s,return_counts=True);cnt=dict(zip(v,c));w=np.array([len(s)/(len(v)*cnt[z]) for z in s],np.float32);dl=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y.astype(np.int64)),torch.from_numpy(w)),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed));o=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=3e-3);m.train()
 for _ in range(45):
  for xb,yb,wb in dl:
   xb=xb.to(dev);shift=int(torch.randint(-12,13,()).item());xb=torch.roll(xb,shift,-1);xb=xb*(1+0.05*torch.randn(xb.shape[0],xb.shape[1],1,device=dev));loss=(nn.functional.cross_entropy(m(xb),yb.to(dev),reduction='none')*wb.to(dev)).mean();o.zero_grad();loss.backward();o.step()
 m.eval();z=[]
 with torch.no_grad():
  for i in range(0,len(q),128):z.append(torch.softmax(m(torch.from_numpy(q[i:i+128]).to(dev)),1).cpu().numpy())
 return np.concatenate(z)
def main():
 p=argparse.ArgumentParser();p.add_argument('--subjects',default='0');a=p.parse_args();d,raw=load_joined(COV,RAW);subs=np.unique(d['subject']) if a.subjects=='all' else [int(x) for x in a.subjects.split(',')];OUT.mkdir(parents=True,exist_ok=True)
 for s in subs:
  tr,he=d['subject']!=s,d['subject']==s;cov=covariance_prob(d,tr,he);temp=prob(raw[tr],d['y'][tr],d['subject'][tr],raw[he],6300+s);rows=[]
  for n,q in {'covariance':cov,'augmented_fusion':.65*cov+.35*temp}.items():
   pr=q.argmax(1);rows.append(dict(variant=n,heldout_subject=s,cell_mean=cell_mean(d['y'][he],pr,d['stream'][he],d['context'][he]),balanced_accuracy=balanced_accuracy_score(d['y'][he],pr)))
  pd.DataFrame(rows).to_csv(OUT/f'subject_{s}.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
