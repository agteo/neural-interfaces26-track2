"""NB-077: channel-dropout + noise regularised wide-Shallow and FBCNet-style nets (LOSO)."""
import argparse, os, sys
from pathlib import Path
import numpy as np, torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS  # noqa: E402
from run_nb067_bandpower_diversity_cv import FBNet, WideShallow, fit_predict  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402

OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-077"


class AugWrap(nn.Module):
    """Train-time channel dropout (p 0.15) and Gaussian noise (0.1 sd) on z-scored input."""
    def __init__(self, inner, p_chan=0.15, noise=0.1):
        super().__init__()
        self.inner, self.p_chan, self.noise = inner, p_chan, noise

    def forward(self, x):
        if self.training:
            x = x - x.mean(-1, keepdim=True)
            x = x / x.std(-1, keepdim=True).clamp_min(1e-6)
            x = x * (torch.rand(x.shape[0], x.shape[1], 1, device=x.device) > self.p_chan).float()
            x = x + self.noise * torch.randn_like(x)
        return self.inner(x)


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
        x = causal_align(raw, d["stream"], cw[train].mean(0)); args = (x[train], d["y"][train], d["subject"][train], x[held])
        res = {}
        for i, off in enumerate(SEED_OFFSETS):
            res[f"shBr{i}"] = fit_predict(lambda c: AugWrap(WideShallow(c)), *args, a.epochs, 7900 + int(h) + off)
            res[f"fbr{i}"] = fit_predict(lambda c: AugWrap(FBNet(c)), *args, a.epochs, 8900 + int(h) + off)
        tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
        print("done", h, flush=True)


if __name__ == "__main__":
    main()
