"""NB-061: frequency-aware temporal-spatial encoder fused with causal OAS."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import DEV, cell_mean  # noqa: E402
from run_nb053_temporal_covariance_pilot import covariance_prob, load_joined  # noqa: E402

COV_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
RAW_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-053/raw_dev.npz"
OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-061"


class FrequencyAwareNet(nn.Module):
    """Fixed mu/beta band separation followed by temporal-spatial filters."""
    BANDS = ((4., 8.), (8., 13.), (13., 30.))
    def __init__(self, n_chans, n_times=480, sfreq=120.):
        super().__init__()
        f = torch.fft.rfftfreq(n_times, d=1 / sfreq)
        self.register_buffer("masks", torch.stack([((f >= lo) & (f < hi)).float() for lo, hi in self.BANDS]))
        self.branches = nn.ModuleList([nn.Sequential(
            nn.Conv1d(n_chans, n_chans, 25, padding=12, groups=n_chans, bias=False),
            nn.Conv1d(n_chans, 16, 1, bias=False), nn.GroupNorm(4, 16), nn.ELU(), nn.AvgPool1d(6),
        ) for _ in self.BANDS])
        self.mixer = nn.Sequential(nn.Conv1d(48, 32, 1, bias=False), nn.GroupNorm(8, 32), nn.ELU(),
                                   nn.Dropout(.2), nn.AdaptiveAvgPool1d(1))
        self.head = nn.Linear(32, 3)
    def embed(self, x):
        x = x - x.mean(-1, keepdim=True); x = x / x.std(-1, keepdim=True).clamp_min(1e-6)
        spec = torch.fft.rfft(x, dim=-1)
        values = [branch(torch.fft.irfft(spec * mask[None, None], n=x.shape[-1], dim=-1))
                  for mask, branch in zip(self.masks, self.branches)]
        return self.mixer(torch.cat(values, 1)).squeeze(-1)
    def forward(self, x): return self.head(self.embed(x))


def probabilities(x_train, y_train, subject_train, x_query, seed, epochs=45, return_embed=False):
    torch.manual_seed(seed); np.random.seed(seed); device = torch.device(DEV)
    model = FrequencyAwareNet(x_train.shape[1]).to(device)
    vals, counts = np.unique(subject_train, return_counts=True)
    scale = {int(v): len(subject_train)/(len(vals)*n) for v,n in zip(vals,counts)}
    weight = np.array([scale[int(s)] for s in subject_train], np.float32)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.int64)), torch.from_numpy(weight)), batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-3); model.train()
    for _ in range(epochs):
        for xb,yb,wb in loader:
            loss=(nn.functional.cross_entropy(model(xb.to(device)),yb.to(device),reduction='none')*wb.to(device)).mean(); opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(x_query),128):
            emb=model.embed(torch.from_numpy(x_query[i:i+128]).to(device)); out.append(emb.cpu().numpy() if return_embed else torch.softmax(model.head(emb),1).cpu().numpy())
    return np.concatenate(out)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--subjects',default='all'); p.add_argument('--epochs',type=int,default=45); p.add_argument('--out-dir',default=str(OUT_DIR)); a=p.parse_args()
    d,raw=load_joined(COV_CACHE,RAW_CACHE); avail=np.unique(d['subject']); subs=avail if a.subjects=='all' else np.array([int(x) for x in a.subjects.split(',')]); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    for s in subs:
        tr,he=d['subject']!=s,d['subject']==s; cov=covariance_prob(d,tr,he); temp=probabilities(raw[tr],d['y'][tr],d['subject'][tr],raw[he],6100+int(s),a.epochs)
        rows=[]
        for name,prob in {'covariance':cov,'frequency_temporal':temp,'fusion_35_temporal':.65*cov+.35*temp}.items():
            pred=prob.argmax(1); rows.append(dict(variant=name,heldout_subject=int(s),cell_mean=cell_mean(d['y'][he],pred,d['stream'][he],d['context'][he]),balanced_accuracy=balanced_accuracy_score(d['y'][he],pred)))
        pd.DataFrame(rows).to_csv(out/f'subject_{s}.csv',index=False); print(pd.DataFrame(rows).to_string(index=False),flush=True)
if __name__=='__main__': main()
