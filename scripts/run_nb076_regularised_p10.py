"""NB-076: P10 session-2/3 probabilities for the aligned regularised variants A, B, C."""
import os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402
from run_nb075_net_regularization_cv import VARIANTS, fit  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-076"


def main():
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    train = (d["subject"] != 9) | (d["stream"] == 11)
    x = causal_align(raw, d["stream"], window_cov(raw.astype(np.float64))[train].mean(0))
    OUT.mkdir(parents=True, exist_ok=True)
    for session, stream in ((2, 12), (3, 13)):
        path = OUT / f"p10_session_{session}.npz"
        if path.exists():
            print("skip", session, flush=True); continue
        held = d["stream"] == stream
        res = {f"{v}{i}": fit(v, x[train], d["y"][train], d["subject"][train], x[held], 45, 7500 + session + off)
               for v in VARIANTS for i, off in enumerate(SEED_OFFSETS)}
        tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
        print("done", session, flush=True)


if __name__ == "__main__":
    main()
