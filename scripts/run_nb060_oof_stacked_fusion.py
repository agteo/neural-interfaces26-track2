"""NB-060: subject-group OOF stacking of causal covariance and temporal scores."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb053_temporal_covariance_pilot import covariance_prob, load_joined  # noqa: E402
from run_nb054_multiscale_temporal_cv import temporal_prob  # noqa: E402

COV_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
RAW_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-053/raw_dev.npz"
OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-060"


def stack_features(covariance, temporal):
    return np.concatenate([covariance, temporal], axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", default="0")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    available = np.unique(d["subject"])
    subjects = available if args.subjects == "all" else np.array([int(x) for x in args.subjects.split(",")])
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for outer_subject in subjects:
        outer_train, outer_held = d["subject"] != outer_subject, d["subject"] == outer_subject
        source_rows = np.flatnonzero(outer_train)
        source_groups = d["subject"][outer_train]
        oof_cov = np.zeros((outer_train.sum(), 3)); oof_temporal = np.zeros_like(oof_cov)
        # GroupKFold prevents a participant from appearing in both stages of
        # any inner prediction. Three folds keeps this screen tractable.
        for fold, (fit_local, held_local) in enumerate(GroupKFold(n_splits=3).split(source_rows, groups=source_groups)):
            fit = np.zeros(len(d["y"]), dtype=bool); held = fit.copy()
            fit[source_rows[fit_local]] = True; held[source_rows[held_local]] = True
            oof_cov[held_local] = covariance_prob(d, fit, held)
            oof_temporal[held_local] = temporal_prob(raw[fit], d["y"][fit], d["subject"][fit], raw[held], args.epochs,
                                                      6000 + 100 * int(outer_subject) + fold)
        x_oof = stack_features(oof_cov, oof_temporal)
        mean, std = x_oof.mean(0), x_oof.std(0) + 1e-6
        stacker = LogisticRegression(C=1.0, max_iter=500).fit((x_oof - mean) / std, d["y"][outer_train])
        cov = covariance_prob(d, outer_train, outer_held)
        temporal = temporal_prob(raw[outer_train], d["y"][outer_train], d["subject"][outer_train], raw[outer_held],
                                 args.epochs, 6100 + int(outer_subject))
        fixed = .65 * cov + .35 * temporal
        stacked = stacker.predict_proba((stack_features(cov, temporal) - mean) / std)
        rows = []
        for name, probability in {"covariance": cov, "fixed_blend": fixed, "oof_stacked": stacked}.items():
            prediction = probability.argmax(1)
            rows.append(dict(variant=name, heldout_subject=int(outer_subject), epochs=args.epochs,
                             cell_mean=cell_mean(d["y"][outer_held], prediction, d["stream"][outer_held], d["context"][outer_held])))
        result = pd.DataFrame(rows); result.to_csv(out_dir / f"subject_{outer_subject}.csv", index=False)
        print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
