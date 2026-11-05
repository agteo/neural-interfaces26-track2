"""NB-046: compact projected-SPD model with causal session normalization.

Development-only LOSO screen.  This intentionally does not load a public-test
array and uses no participant identity at inference; identities are used only
to form source folds and balanced source losses.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-046"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RANK, N0, EPOCHS, LR, WEIGHT_DECAY, SEED = 10, 30, 80, 3e-3, 1e-3, 46


def eig_apply(mats, fn):
    values, vectors = torch.linalg.eigh(mats)
    return (vectors * fn(values).unsqueeze(-2)) @ vectors.transpose(-1, -2)


def upper(mats):
    n = mats.shape[-1]
    rows, cols = torch.triu_indices(n, n, device=mats.device)
    scale = torch.where(rows == cols, 1.0, 2.0 ** 0.5).to(mats)
    return mats[..., rows, cols] * scale


def cell_mean(y, pred, stream, context):
    cells = np.column_stack([stream, context])
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    return float(np.mean([balanced_accuracy_score(y[inverse == i], pred[inverse == i])
                          for i in range(inverse.max() + 1)]))


def load_development(path):
    z = np.load(path)
    keys = ("cov", "y", "subject", "stream", "context", "onset", "run")
    data = {key: np.concatenate([z[f"train_{key}"], z[f"val_{key}"]]) for key in keys}
    data["original_row"] = np.arange(len(data["y"]))
    order = np.lexsort((data["onset"], data["run"], data["stream"]))
    return {key: value[order] for key, value in data.items()}


class ProjectedSPD(torch.nn.Module):
    def __init__(self, bands, chans, rank):
        super().__init__()
        self.projection = torch.nn.Parameter(torch.randn(bands, chans, rank) * 0.05)
        n_features = bands * rank * (rank + 1) // 2
        self.head = torch.nn.Linear(n_features, 3, dtype=torch.float64)

    def projected(self, cov):
        # QR maintains full-rank, orthonormal spatial filters while allowing
        # end-to-end optimization of their unconstrained parameters.
        q = torch.linalg.qr(self.projection, mode="reduced").Q
        return q.transpose(-1, -2).unsqueeze(0) @ cov @ q.unsqueeze(0)


def causal_features(projected, stream, source_streams, m_train):
    out = torch.empty((len(projected), projected.shape[1] * projected.shape[-1] * (projected.shape[-1] + 1) // 2),
                      dtype=projected.dtype, device=projected.device)
    for value in source_streams:
        idx = torch.as_tensor(np.flatnonzero(stream == value), device=projected.device)
        logc = eig_apply(projected[idx], torch.log)
        t = torch.arange(1, len(idx) + 1, dtype=projected.dtype, device=projected.device).view(-1, 1, 1, 1)
        ref = (N0 * m_train.unsqueeze(0) + logc.cumsum(0)) / (N0 + t)
        white = eig_apply(ref, lambda x: torch.exp(-x / 2.0))
        out[idx] = upper(eig_apply(white @ projected[idx] @ white, torch.log)).flatten(1)
    return out


def source_weights(subject):
    weight = np.empty(len(subject), dtype=np.float64)
    for value in np.unique(subject):
        mask = subject == value
        weight[mask] = 1.0 / mask.sum()
    return weight / weight.mean()


def train_and_predict(cov, y, subject, stream, heldout):
    torch.manual_seed(SEED + int(heldout))
    train = subject != heldout
    held = ~train
    model = ProjectedSPD(cov.shape[1], cov.shape[-1], RANK).to(DEVICE).double()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    y_train = torch.as_tensor(y[train], dtype=torch.long, device=DEVICE)
    weights = torch.as_tensor(source_weights(subject[train]), dtype=torch.float64, device=DEVICE)
    source_streams, held_streams = np.unique(stream[train]), np.unique(stream[held])
    for _ in range(EPOCHS):
        projected = model.projected(cov)
        logc = eig_apply(projected[train], torch.log)
        m_train = logc.mean(0)
        features = causal_features(projected, stream, source_streams, m_train)[train]
        mean, std = features.mean(0), features.std(0).clamp_min(1e-6)
        logits = model.head((features - mean) / std)
        loss = (torch.nn.functional.cross_entropy(logits, y_train, reduction="none") * weights).mean()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    with torch.no_grad():
        projected = model.projected(cov)
        m_train = eig_apply(projected[train], torch.log).mean(0)
        x_train = causal_features(projected, stream, source_streams, m_train)[train]
        x_held = causal_features(projected, stream, held_streams, m_train)[held]
        mean, std = x_train.mean(0), x_train.std(0).clamp_min(1e-6)
        probability = torch.softmax(model.head((x_held - mean) / std), dim=1).cpu().numpy()
    return probability.argmax(1), probability


def atomic_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(CACHE))
    parser.add_argument("--out-dir", default=str(OUT))
    args = parser.parse_args()
    data = load_development(args.cache)
    cov = torch.as_tensor(data["cov"], dtype=torch.float64, device=DEVICE)
    pred = np.empty(len(data["y"]), dtype=int)
    probability = np.empty((len(data["y"]), 3))
    scores = []
    for heldout in np.unique(data["subject"]):
        mask = data["subject"] == heldout
        pred[mask], probability[mask] = train_and_predict(cov, data["y"], data["subject"], data["stream"], heldout)
        scores.append(cell_mean(data["y"][mask], pred[mask], data["stream"][mask], data["context"][mask]))
        print(f"heldout={heldout} score={scores[-1]:.4f}", flush=True)
    out = Path(args.out_dir)
    atomic_csv(pd.DataFrame([dict(variant="projected_causal", rank=RANK, n0=N0, epochs=EPOCHS,
                                  loso_cell_mean=float(np.mean(scores)), loso_sd=float(np.std(scores, ddof=1)),
                                  fold_scores=json.dumps([round(x, 4) for x in scores]))]),
               out / "results_nb046.csv")
    atomic_csv(pd.DataFrame(dict(original_row=data["original_row"], subject=data["subject"], stream=data["stream"],
                                 context=data["context"], y=data["y"], prediction=pred,
                                 p0=probability[:, 0], p1=probability[:, 1], p2=probability[:, 2])),
               out / "oof_projected_causal.csv")


if __name__ == "__main__":
    main()
