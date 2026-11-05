"""NB-055: chronological P10 guard for the LOSO-selected NB-054 blend."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb053_temporal_covariance_pilot import covariance_prob, load_joined  # noqa: E402
from run_nb054_multiscale_temporal_cv import temporal_prob  # noqa: E402

COV_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
RAW_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-053/raw_dev.npz"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-055/p10_guard.csv"


def main():
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    # Validated map: P10 streams 11/12/13 are sessions 1/2/3.  P10 session 1
    # is permissible labelled history; later sessions are never used to fit.
    train = (d["subject"] != 9) | (d["stream"] == 11)
    rows = []
    for session, stream in ((2, 12), (3, 13)):
        held = d["stream"] == stream
        cov = covariance_prob(d, train, held)
        temporal = temporal_prob(raw[train], d["y"][train], d["subject"][train], raw[held], 45, 5500 + session)
        probabilities = {"covariance": cov,
                         "nb054_blend_35_temporal": .65 * cov + .35 * temporal}
        for name, probability in probabilities.items():
            rows.append(dict(variant=name, p10_session=session, stream=stream,
                             cell_mean_balanced_accuracy=cell_mean(
                                 d["y"][held], probability.argmax(1),
                                 d["stream"][held], d["context"][held])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUT, index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
