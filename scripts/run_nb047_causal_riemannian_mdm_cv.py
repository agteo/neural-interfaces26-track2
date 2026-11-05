"""NB-047: causal-recentered bandwise Riemannian prototype classifier, LOSO."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-047"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N0, C, MEAN_ITERS = 30, 1.0, 10


def eig_apply(mats, fn):
    values, vectors = torch.linalg.eigh(mats)
    return (vectors * fn(values).unsqueeze(-2)) @ vectors.transpose(-1, -2)


def riemann_mean(cov):
    mean = cov.mean(0)
    for _ in range(MEAN_ITERS):
        inverse_sqrt = eig_apply(mean, lambda x: x.rsqrt())
        sqrt = eig_apply(mean, torch.sqrt)
        tangent = eig_apply(inverse_sqrt.unsqueeze(0) @ cov @ inverse_sqrt.unsqueeze(0), torch.log).mean(0)
        mean = sqrt @ eig_apply(tangent, torch.exp) @ sqrt
    return mean


def causal_recenter(cov, logc, stream, reference, values):
    out = torch.empty_like(cov)
    for value in values:
        idx = torch.as_tensor(np.flatnonzero(stream == value), device=cov.device)
        sequence = logc[idx]
        t = torch.arange(1, len(idx) + 1, device=cov.device, dtype=cov.dtype).view(-1, 1, 1, 1)
        current = (N0 * reference.unsqueeze(0) + sequence.cumsum(0)) / (N0 + t)
        white = eig_apply(current, lambda x: torch.exp(-x / 2))
        out[idx] = white @ cov[idx] @ white
    return out


def distance_features(cov, prototypes):
    pieces = []
    for label in range(3):
        inverse_sqrt = eig_apply(prototypes[label], lambda x: x.rsqrt())
        log = eig_apply(inverse_sqrt.unsqueeze(0) @ cov @ inverse_sqrt.unsqueeze(0), torch.log)
        pieces.append(torch.linalg.matrix_norm(log, dim=(-2, -1)))
    return torch.cat(pieces, dim=1)


def cell_mean(y, pred, stream, context):
    cells = np.column_stack([stream, context])
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    return float(np.mean([balanced_accuracy_score(y[inverse == i], pred[inverse == i])
                          for i in range(inverse.max() + 1)]))


def load_dev(path):
    z = np.load(path)
    keys = ("cov", "y", "subject", "stream", "context", "onset", "run")
    d = {key: np.concatenate([z[f"train_{key}"], z[f"val_{key}"]]) for key in keys}
    d["original_row"] = np.arange(len(d["y"]))
    order = np.lexsort((d["onset"], d["run"], d["stream"]))
    return {key: value[order] for key, value in d.items()}


def fit_predict(x_train, y_train, x_test):
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    head = LogisticRegression(C=C, max_iter=500).fit((x_train - mean) / std, y_train)
    probability = head.predict_proba((x_test - mean) / std)
    return probability.argmax(1), probability


def atomic_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(CACHE))
    parser.add_argument("--out-dir", default=str(OUT))
    args = parser.parse_args()
    d = load_dev(args.cache)
    cov = torch.as_tensor(d["cov"], dtype=torch.float64, device=DEVICE)
    logc = eig_apply(cov, torch.log)
    prediction = np.empty(len(d["y"]), dtype=int)
    probability = np.empty((len(d["y"]), 3))
    mdm_prediction = np.empty(len(d["y"]), dtype=int)
    folds = []
    for heldout in np.unique(d["subject"]):
        train = d["subject"] != heldout
        held = ~train
        reference = logc[train].mean(0)
        recentered = causal_recenter(cov, logc, d["stream"], reference, np.unique(d["stream"]))
        prototypes = torch.stack([riemann_mean(recentered[train][d["y"][train] == label]) for label in range(3)])
        feature = distance_features(recentered, prototypes).cpu().numpy()
        prediction[held], probability[held] = fit_predict(feature[train], d["y"][train], feature[held])
        mdm_prediction[held] = np.stack([feature[held, label * 7:(label + 1) * 7].mean(1) for label in range(3)], 1).argmin(1)
        folds.append(cell_mean(d["y"][held], prediction[held], d["stream"][held], d["context"][held]))
        print(f"heldout={heldout} score={folds[-1]:.4f}", flush=True)
    out = Path(args.out_dir)
    atomic_csv(pd.DataFrame([dict(variant="riemannian_distance_lr", n0=N0, C=C,
                                  loso_cell_mean=float(np.mean(folds)), loso_sd=float(np.std(folds, ddof=1)),
                                  mdm_cell_mean=cell_mean(d["y"], mdm_prediction, d["stream"], d["context"]),
                                  fold_scores=json.dumps([round(x, 4) for x in folds]))]), out / "results_nb047.csv")
    atomic_csv(pd.DataFrame(dict(original_row=d["original_row"], subject=d["subject"], stream=d["stream"],
                                 context=d["context"], y=d["y"], prediction=prediction,
                                 mdm_prediction=mdm_prediction, p0=probability[:, 0],
                                 p1=probability[:, 1], p2=probability[:, 2])), out / "oof_riemannian_distance_lr.csv")


if __name__ == "__main__":
    main()
