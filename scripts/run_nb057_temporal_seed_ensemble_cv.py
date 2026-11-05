"""NB-057: LOSO screen of a fixed three-seed multiscale temporal ensemble."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb053_temporal_covariance_pilot import covariance_prob, load_joined  # noqa: E402
from run_nb054_multiscale_temporal_cv import temporal_prob  # noqa: E402

COV_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
RAW_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-053/raw_dev.npz"
OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-057"
SEED_OFFSETS = (0, 17, 34)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", default="all")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    available = np.unique(d["subject"])
    subjects = available if args.subjects == "all" else np.array([int(x) for x in args.subjects.split(",")])
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for heldout in subjects:
        train, held = d["subject"] != heldout, d["subject"] == heldout
        cov = covariance_prob(d, train, held)
        temporal = [temporal_prob(raw[train], d["y"][train], d["subject"][train], raw[held], args.epochs,
                                  5400 + int(heldout) + offset) for offset in SEED_OFFSETS]
        single, ensemble = temporal[0], np.mean(temporal, axis=0)
        probabilities = {"covariance": cov,
                         "single_blend_35_temporal": .65 * cov + .35 * single,
                         "ensemble_temporal": ensemble,
                         "ensemble_blend_35_temporal": .65 * cov + .35 * ensemble}
        rows = []
        for name, prob in probabilities.items():
            pred = prob.argmax(1)
            rows.append(dict(variant=name, heldout_subject=int(heldout), epochs=args.epochs,
                             cell_mean=cell_mean(d["y"][held], pred, d["stream"][held], d["context"][held]),
                             balanced_accuracy=balanced_accuracy_score(d["y"][held], pred)))
        pd.DataFrame(rows).to_csv(out_dir / f"subject_{heldout}.csv", index=False)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
