"""NB-075: regularisation variants of the aligned Shallow net (LOSO)."""
import argparse, copy, os, sys
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import DEV  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS, ShallowNet  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402

OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-075"


class NoisyShallow(ShallowNet):
    """Shallow net with train-time channel dropout and noise on the z-scored input."""
    def __init__(self, c, p_chan=0.0, noise=0.0, drop=0.5):
        super().__init__(c)
        self.p_chan, self.noise = p_chan, noise
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = x - x.mean(-1, keepdim=True)
        x = x / x.std(-1, keepdim=True).clamp_min(1e-6)
        if self.training:
            if self.p_chan:
                x = x * (torch.rand(x.shape[0], x.shape[1], 1, device=x.device) > self.p_chan).float()
            if self.noise:
                x = x + self.noise * torch.randn_like(x)
        x = self.bn(self.spatial(self.temporal(x[:, None])))
        x = torch.log(self.pool(x ** 2).clamp_min(1e-6))
        return self.head(self.drop(x.flatten(1)))


VARIANTS = {  # name: (kwargs, weight decay, mixup, label smoothing, swa)
    "A": (dict(), 1e-2, 0.4, 0.1, False),
    "B": (dict(p_chan=0.15, noise=0.1), 1e-2, 0.0, 0.0, False),
    "C": (dict(drop=0.7), 5e-2, 0.0, 0.0, True),
}


def fit(name, x_train, y_train, subject_train, x_test, epochs, seed):
    kw, wd, mix, ls, swa = VARIANTS[name]
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(DEV); model = NoisyShallow(x_train.shape[1], **kw).to(dev)
    model(torch.from_numpy(x_train[:2]).to(dev))
    w = group_weights(subject_train).astype(np.float32)
    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.int64)), torch.from_numpy(w))
    loader = DataLoader(ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
    avg, n_avg = None, 0
    for ep in range(epochs):
        model.train()
        for xb, yb, wb in loader:
            xb, yb, wb = xb.to(dev), yb.to(dev), wb.to(dev)
            if mix:
                lam = float(np.random.beta(mix, mix)); perm = torch.randperm(len(xb), device=dev)
                out = model(lam * xb + (1 - lam) * xb[perm])
                loss = (lam * nn.functional.cross_entropy(out, yb, reduction="none", label_smoothing=ls)
                        + (1 - lam) * nn.functional.cross_entropy(out, yb[perm], reduction="none", label_smoothing=ls))
            else:
                loss = nn.functional.cross_entropy(model(xb), yb, reduction="none", label_smoothing=ls)
            loss = (loss * wb).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if swa and ep >= epochs - 10:
            sd = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
            avg = sd if avg is None else {k: avg[k] + sd[k] for k in avg}; n_avg += 1
    if swa:
        model.load_state_dict({k: (v / n_avg).to(model.state_dict()[k].dtype) if v.is_floating_point() else model.state_dict()[k]
                               for k, v in avg.items()})
        model.train()  # refresh BN statistics with averaged weights
        with torch.no_grad():
            for xb, _, _ in loader:
                model(xb.to(dev))
    model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(x_test), 128):
            out.append(torch.softmax(model(torch.from_numpy(x_test[s:s + 128]).to(dev)), 1).cpu().numpy())
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", default="all"); p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--out-dir", default=str(OUT_DIR)); a = p.parse_args()
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    avail = np.unique(d["subject"])
    subjects = avail if a.subjects == "all" else np.array([int(x) for x in a.subjects.split(",")])
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    cw = window_cov(raw.astype(np.float64))
    for h in subjects:
        path = out / f"probs_subject_{h}.npz"
        if path.exists():
            print("skip", h, flush=True); continue
        train, held = d["subject"] != h, d["subject"] == h
        x = causal_align(raw, d["stream"], cw[train].mean(0))
        res = {f"{v}{i}": fit(v, x[train], d["y"][train], d["subject"][train], x[held], a.epochs, 7500 + int(h) + off)
               for v in VARIANTS for i, off in enumerate(SEED_OFFSETS)}
        tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
        print("done", h, flush=True)


if __name__ == "__main__":
    main()
