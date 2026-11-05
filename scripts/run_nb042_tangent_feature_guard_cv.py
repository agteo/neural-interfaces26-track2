"""NB-042: source-q99 clipping of current tangent features; LOSO only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_nb040_robust_session_reference_cv import (
    C, DEV, N0, _eig_fn, cell_mean, fit_predict_proba, load_development,
    log_cov_all, matrix_log, upper,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-042/results_nb042.csv"
VARIANTS = {"base": None, "tangent_q99": 0.99}


def streams(stream, values):
    return [np.flatnonzero(stream == value) for value in values]


def tangent_norms(logc, cov, stream, reference, values):
    values_out = []
    for idx in streams(stream, values):
        ref = reference.clone()
        for t, row in enumerate(idx, 1):
            ref = ref + (logc[row] - ref) / (N0 + t)
            white = _eig_fn(ref, lambda x: torch.exp(-x / 2))
            tangent = matrix_log(white @ cov[row] @ white)
            values_out.append(torch.linalg.matrix_norm(tangent, dim=(-2, -1)) / (logc.shape[-1] ** 0.5))
    return torch.stack(values_out).cpu().numpy()


def features(logc, cov, stream, reference, values, scales):
    n_features = logc.shape[1] * logc.shape[-1] * (logc.shape[-1] + 1) // 2
    out = np.empty((len(logc), n_features))
    for idx in streams(stream, values):
        ref = reference.clone()
        for t, row in enumerate(idx, 1):
            ref = ref + (logc[row] - ref) / (N0 + t)
            white = _eig_fn(ref, lambda x: torch.exp(-x / 2))
            tangent = matrix_log(white @ cov[row] @ white)
            if scales is not None:
                norm = torch.linalg.matrix_norm(tangent, dim=(-2, -1)) / (logc.shape[-1] ** 0.5)
                weight = torch.minimum(torch.ones_like(norm), scales / norm.clamp_min(1e-12))
                tangent = tangent * weight[:, None, None]
            out[row] = upper(tangent).flatten().cpu().numpy()
    return out


def atomic(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(CACHE))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    args = parser.parse_args()
    dev = load_development(args.cache)
    logc = torch.as_tensor(log_cov_all(dev["cov"]), dtype=torch.float64, device=DEV)
    cov = torch.as_tensor(dev["cov"], dtype=torch.float64, device=DEV)
    rows = []
    for name in args.variants.split(","):
        pred, scores = np.empty(len(dev["y"]), int), []
        for heldout in np.unique(dev["subject"]):
            train = dev["subject"] != heldout
            train_streams, held_streams = np.unique(dev["stream"][train]), np.unique(dev["stream"][~train])
            reference = logc[train].mean(0)
            scales = None if VARIANTS[name] is None else torch.as_tensor(
                np.maximum(np.quantile(tangent_norms(logc, cov, dev["stream"], reference, train_streams), VARIANTS[name], axis=0), 1e-12), dtype=torch.float64, device=DEV)
            X_train = features(logc, cov, dev["stream"], reference, train_streams, scales)[train]
            X_held = features(logc, cov, dev["stream"], reference, held_streams, scales)[~train]
            predicted, _ = fit_predict_proba(X_train, dev["y"][train], X_held)
            pred[~train] = predicted
            scores.append(cell_mean(dev["y"][~train], predicted, dev["stream"][~train], dev["context"][~train]))
        rows.append(dict(variant=name, n0=N0, C=C, loso_cell_mean=float(np.mean(scores)), loso_sd=float(np.std(scores, ddof=1)), fold_scores=json.dumps([round(x, 4) for x in scores])))
        out_path = Path(args.out)
        atomic(pd.DataFrame(rows), out_path)
        atomic(pd.DataFrame({"original_row": dev["original_row"], "y": dev["y"], "prediction": pred}),
               out_path.parent / f"oof_{name}.csv")
        print(rows[-1], flush=True)


if __name__ == "__main__":
    main()
