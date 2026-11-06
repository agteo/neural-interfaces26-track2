"""NB-059: P10 chronology guard for NB-058 full causal logit centering."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb053_temporal_covariance_pilot import covariance_prob, load_joined  # noqa: E402
from run_nb058_causal_temporal_logit_centering import causal_center, softmax, train_and_logits  # noqa: E402

COV_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
RAW_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-053/raw_dev.npz"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-059/p10_guard.csv"


def main():
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    train = (d["subject"] != 9) | (d["stream"] == 11)
    source_logits = train_and_logits(raw[train], d["y"][train], d["subject"][train], raw[train], 5900)
    source_mean = source_logits.mean(0)
    rows = []
    for session, stream in ((2, 12), (3, 13)):
        held = d["stream"] == stream
        cov = covariance_prob(d, train, held)
        logits = train_and_logits(raw[train], d["y"][train], d["subject"][train], raw[held], 5900)
        probabilities = {
            "nb054_matched": .65 * cov + .35 * softmax(logits),
            "nb058_gamma1": .65 * cov + .35 * softmax(causal_center(logits, d["stream"][held], source_mean, 1.0)),
        }
        for name, probability in probabilities.items():
            rows.append(dict(variant=name, p10_session=session, stream=stream,
                             cell_mean_balanced_accuracy=cell_mean(d["y"][held], probability.argmax(1),
                                                                    d["stream"][held], d["context"][held])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows); result.to_csv(OUT, index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
