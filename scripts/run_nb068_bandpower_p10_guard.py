"""NB-068: chronological P10 guard for the NB-067 primary fusion."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb053_temporal_covariance_pilot import covariance_prob, load_joined  # noqa: E402
from run_nb054_multiscale_temporal_cv import temporal_prob  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS, balanced_cov_prob, shallow_prob  # noqa: E402
from run_nb067_bandpower_diversity_cv import FBNet, WideShallow, fit_predict  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-068/p10_guard.csv"


def main():
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    train = (d["subject"] != 9) | (d["stream"] == 11)
    rows = []
    for session, stream in ((2, 12), (3, 13)):
        held = d["stream"] == stream
        args = (raw[train], d["y"][train], d["subject"][train], raw[held])
        cov, covbal = covariance_prob(d, train, held), balanced_cov_prob(d, train, held)
        ms = np.mean([temporal_prob(*args, 45, 5500 + session + o) for o in SEED_OFFSETS], 0)
        sh = np.mean([shallow_prob(*args, 45, 6600 + session + o) for o in SEED_OFFSETS], 0)
        shB = np.mean([fit_predict(WideShallow, *args, 45, 7700 + session + o) for o in SEED_OFFSETS], 0)
        fb = np.mean([fit_predict(FBNet, *args, 45, 8800 + session + o) for o in SEED_OFFSETS], 0)
        bp = (sh + shB + fb) / 3
        V = {"covariance": cov, "nb065_primary": .5 * covbal + .25 * ms + .25 * sh,
             "bandpower3_ens": bp, "nb067_primary": .4 * covbal + .1 * ms + .5 * bp}
        for name, p in V.items():
            rows.append(dict(variant=name, p10_session=session, stream=stream,
                             cell_mean_balanced_accuracy=cell_mean(d["y"][held], p.argmax(1), d["stream"][held], d["context"][held])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    r = pd.DataFrame(rows); tmp = OUT.with_suffix(".tmp"); r.to_csv(tmp, index=False); os.replace(tmp, OUT)
    print(r.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
