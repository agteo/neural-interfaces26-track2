"""NB-070: Shallow nets on causally spatially-whitened raw windows (LOSO)."""
import argparse, os, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS, shallow_prob  # noqa: E402

OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-070"
N0, ALPHA = 30, 0.1


def window_cov(x):
    x = x - x.mean(-1, keepdims=True)
    c = np.einsum("nct,ndt->ncd", x, x) / (x.shape[-1] - 1)
    tr = np.trace(c, axis1=1, axis2=2)[:, None, None] / c.shape[-1]
    return (1 - ALPHA) * c + ALPHA * tr * np.eye(c.shape[-1])[None]


def causal_align(x, stream, prior):
    """Whiten each window by its running same-session reference (data are in acquisition order)."""
    c = window_cov(x.astype(np.float64)); out = np.empty_like(x)
    for s in np.unique(stream):
        idx = np.where(stream == s)[0]
        run = np.cumsum(c[idx], axis=0)
        for k, i in enumerate(idx):
            ref = (N0 * prior + run[k]) / (N0 + k + 1)
            w, v = np.linalg.eigh(ref)
            white = (v * (w.clip(1e-10) ** -0.5)) @ v.T
            out[i] = (white @ x[i].astype(np.float64)).astype(np.float32)
    return out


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
        aligned = causal_align(raw, d["stream"], cw[train].mean(0))
        res = {f"sha{i}": shallow_prob(aligned[train], d["y"][train], d["subject"][train], aligned[held],
                                       a.epochs, 6500 + int(h) + off) for i, off in enumerate(SEED_OFFSETS)}
        tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
        print("done", h, flush=True)


if __name__ == "__main__":
    main()
