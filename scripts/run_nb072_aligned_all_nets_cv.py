"""NB-072: causally aligned multiscale, wide-Shallow and FBCNet-style nets (LOSO)."""
import argparse, os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb054_multiscale_temporal_cv import temporal_prob  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS  # noqa: E402
from run_nb067_bandpower_diversity_cv import FBNet, WideShallow, fit_predict  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402

OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-072"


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
            res[f"msa{i}"] = temporal_prob(*args, a.epochs, 5400 + int(h) + off)
            res[f"shBa{i}"] = fit_predict(WideShallow, *args, a.epochs, 7600 + int(h) + off)
            res[f"fba{i}"] = fit_predict(FBNet, *args, a.epochs, 8700 + int(h) + off)
        tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
        print("done", h, flush=True)


if __name__ == "__main__":
    main()
