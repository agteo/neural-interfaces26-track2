"""NB-073: save P10 session-2/3 probabilities for aligned and unaligned nets."""
import os, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb054_multiscale_temporal_cv import temporal_prob  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS, balanced_cov_prob, shallow_prob  # noqa: E402
from run_nb067_bandpower_diversity_cv import FBNet, WideShallow, fit_predict  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-073"


def fams(args, session):
    r = {}
    for i, o in enumerate(SEED_OFFSETS):
        r[f"ms{i}"] = temporal_prob(*args, 45, 5500 + session + o)
        r[f"sh{i}"] = shallow_prob(*args, 45, 6600 + session + o)
        r[f"shB{i}"] = fit_predict(WideShallow, *args, 45, 7700 + session + o)
        r[f"fb{i}"] = fit_predict(FBNet, *args, 45, 8800 + session + o)
    return r


def main():
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    train = (d["subject"] != 9) | (d["stream"] == 11)
    aligned = causal_align(raw, d["stream"], window_cov(raw.astype(np.float64))[train].mean(0))
    OUT.mkdir(parents=True, exist_ok=True)
    for session, stream in ((2, 12), (3, 13)):
        path = OUT / f"p10_session_{session}.npz"
        if path.exists():
            print("skip", session, flush=True); continue
        held = d["stream"] == stream
        res = {"y": d["y"][held], "stream": d["stream"][held], "context": d["context"][held],
               "covbal": balanced_cov_prob(d, train, held)}
        for k, v in fams((raw[train], d["y"][train], d["subject"][train], raw[held]), session).items():
            res[k] = v
        for k, v in fams((aligned[train], d["y"][train], d["subject"][train], aligned[held]), session).items():
            res[k.replace("ms", "msa").replace("sh", "sha", 1) if False else {"ms": "msa", "sh": "sha", "shB": "shBa", "fb": "fba"}[k.rstrip("0123456789")] + k[-1]] = v
        tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
        print("done", session, flush=True)


if __name__ == "__main__":
    main()
