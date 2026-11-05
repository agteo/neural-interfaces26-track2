"""NB-048: low-resource head screen on NB-036 causal features; LOSO only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from run_nb040_robust_session_reference_cv import (
    DEV, cell_mean, load_development, log_cov_all, featurize,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-048/results_nb048.csv"
N0 = 30
VARIANTS = ("base_lr", "subject_balanced_lr", "session_balanced_lr", "pca128_rbf_svc")


def group_weights(values):
    result = np.empty(len(values), dtype=np.float64)
    for value in np.unique(values):
        mask = values == value
        result[mask] = 1.0 / mask.sum()
    return result / result.mean()


def predict(name, x_train, y_train, subject_train, stream_train, x_test):
    if name in ("base_lr", "subject_balanced_lr", "session_balanced_lr"):
        mean, std = x_train.mean(0), x_train.std(0) + 1e-6
        head = LogisticRegression(C=1e-3, max_iter=500)
        weights = subject_train if name == "subject_balanced_lr" else stream_train
        kwargs = {"sample_weight": group_weights(weights)} if name != "base_lr" else {}
        head.fit((x_train - mean) / std, y_train, **kwargs)
        return head.predict((x_test - mean) / std)
    if name == "pca128_rbf_svc":
        head = make_pipeline(StandardScaler(), PCA(n_components=128, svd_solver="randomized",
                                                   iterated_power=3, random_state=48),
                             SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced"))
        return head.fit(x_train, y_train).predict(x_test)
    raise ValueError(name)


def atomic_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(CACHE))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    args = parser.parse_args()
    variants = args.variants.split(",")
    d = load_development(args.cache)
    logc = torch.as_tensor(log_cov_all(d["cov"]), dtype=torch.float64, device=DEV)
    cov = torch.as_tensor(d["cov"], dtype=torch.float64, device=DEV)
    scores = {name: [] for name in variants}
    for heldout in np.unique(d["subject"]):
        train = d["subject"] != heldout
        held = ~train
        reference = logc[train].mean(0)
        x_train = featurize(logc, cov, d["stream"], reference, np.unique(d["stream"][train]), None)[0][train]
        x_held = featurize(logc, cov, d["stream"], reference, np.unique(d["stream"][held]), None)[0][held]
        for name in variants:
            pred = predict(name, x_train, d["y"][train], d["subject"][train], d["stream"][train], x_held)
            score = cell_mean(d["y"][held], pred, d["stream"][held], d["context"][held])
            scores[name].append(score)
            print(f"variant={name} heldout={heldout} score={score:.4f}", flush=True)
    rows = [dict(variant=name, loso_cell_mean=float(np.mean(value)),
                 loso_sd=float(np.std(value, ddof=1)), fold_scores=json.dumps([round(x, 4) for x in value]))
            for name, value in scores.items()]
    atomic_csv(pd.DataFrame(rows), Path(args.out))


if __name__ == "__main__":
    main()
