"""NB-066: chronological P10 guard for the NB-065 primary fusion."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb053_temporal_covariance_pilot import covariance_prob, load_joined  # noqa: E402
from run_nb054_multiscale_temporal_cv import temporal_prob  # noqa: E402
from run_nb065_diverse_fusion_cv import (COV_CACHE, RAW_CACHE, SEED_OFFSETS,  # noqa: E402
                                         balanced_cov_prob, shallow_prob)

OUT = ROOT / "tracks/bci_decoding/outputs/NB-066/p10_guard.csv"


def main():
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    train = (d["subject"] != 9) | (d["stream"] == 11)
    rows = []
    for session, stream in ((2, 12), (3, 13)):
        held = d["stream"] == stream
        cov, covbal = covariance_prob(d, train, held), balanced_cov_prob(d, train, held)
        ms = np.mean([temporal_prob(raw[train], d["y"][train], d["subject"][train], raw[held], 45,
                                    5500 + session + o) for o in SEED_OFFSETS], 0)
        sh = np.mean([shallow_prob(raw[train], d["y"][train], d["subject"][train], raw[held], 45,
                                   6600 + session + o) for o in SEED_OFFSETS], 0)
        variants = {"covariance": cov, "nb057_cov_ms_65_35": .65 * cov + .35 * ms,
                    "shallow_ens": sh,
                    "nb065_primary": .5 * covbal + .25 * ms + .25 * sh}
        for name, p in variants.items():
            rows.append(dict(variant=name, p10_session=session, stream=stream,
                             cell_mean_balanced_accuracy=cell_mean(
                                 d["y"][held], p.argmax(1), d["stream"][held], d["context"][held])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    tmp = OUT.with_suffix(".tmp"); result.to_csv(tmp, index=False); os.replace(tmp, OUT)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
