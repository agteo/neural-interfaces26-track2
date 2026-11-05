"""NB-053: one-fold raw-temporal plus causal-covariance fusion screen.

This is deliberately a small LOSO feasibility test.  It uses only development
train/validation windows, fits every transform on source subjects, and uses
fixed probability blends rather than a target-fitted fusion head.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import (  # noqa: E402
    DEV, cell_mean, featurize, log_cov_all,
)

COV_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
RAW_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-053/raw_dev.npz"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-053/results_nb053_pilot.csv"
N0 = 30


class TemporalNet(nn.Module):
    """Small stateless temporal encoder; normalization is window-local."""
    def __init__(self, n_chans):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_chans, n_chans, 25, padding=12, groups=n_chans, bias=False),
            nn.ELU(), nn.Conv1d(n_chans, 24, 1), nn.ELU(),
            nn.AvgPool1d(8), nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(24, 3)

    def forward(self, x):
        x = x - x.mean(-1, keepdim=True)
        x = x / x.std(-1, keepdim=True).clamp_min(1e-6)
        return self.head(self.features(x).squeeze(-1))


def load_joined(cov_path, raw_path):
    """Load cached development data and assert the exact raw/covariance join."""
    covz, rawz = np.load(cov_path), np.load(raw_path)
    def combine(z, name):
        return np.concatenate([z[f"train_{name}"], z[f"val_{name}"]])
    cov = {name: combine(covz, name) for name in
           ("cov", "y", "subject", "record", "stream", "context", "onset", "run")}
    raw = {name: combine(rawz, name) for name in
           ("x", "y", "subject", "record", "stream", "context", "onset", "run")}
    key = lambda d: np.rec.fromarrays(
        [d["subject"], d["record"], d["stream"], d["run"], np.round(d["onset"], 4)],
        names="subject,record,stream,run,onset")
    cov_order = np.argsort(key(cov), order=("subject", "record", "stream", "run", "onset"))
    raw_order = np.argsort(key(raw), order=("subject", "record", "stream", "run", "onset"))
    for name in cov:
        cov[name] = cov[name][cov_order]
    for name in raw:
        raw[name] = raw[name][raw_order]
    assert np.array_equal(key(cov), key(raw)), "raw cache does not match covariance cache"
    assert np.array_equal(cov["y"], raw["y"])
    # Causal features require replay in acquisition order within every stream.
    order = np.lexsort((cov["onset"], cov["run"], cov["stream"]))
    return {name: value[order] for name, value in cov.items()}, raw["x"][order]


def temporal_prob(x_train, y_train, subject_train, x_test, epochs, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device(DEV)
    model = TemporalNet(x_train.shape[1]).to(device)
    classes, counts = np.unique(subject_train, return_counts=True)
    subject_weight = {int(c): len(subject_train) / (len(classes) * n)
                      for c, n in zip(classes, counts)}
    weights = np.array([subject_weight[int(s)] for s in subject_train], dtype=np.float32)
    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.int64)),
                       torch.from_numpy(weights))
    loader = DataLoader(ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    model.train()
    for _ in range(epochs):
        for xb, yb, wb in loader:
            logits = model(xb.to(device))
            loss = (nn.functional.cross_entropy(logits, yb.to(device), reduction="none") * wb.to(device)).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    model.eval(); chunks = []
    with torch.no_grad():
        for start in range(0, len(x_test), 128):
            chunks.append(torch.softmax(model(torch.from_numpy(x_test[start:start + 128]).to(device)), 1).cpu().numpy())
    return np.concatenate(chunks)


def covariance_prob(d, train, held):
    logc = torch.as_tensor(log_cov_all(d["cov"]), dtype=torch.float64, device=DEV)
    cov = torch.as_tensor(d["cov"], dtype=torch.float64, device=DEV)
    reference = logc[train].mean(0)
    x_train = featurize(logc, cov, d["stream"], reference, np.unique(d["stream"][train]), None)[0][train]
    x_held = featurize(logc, cov, d["stream"], reference, np.unique(d["stream"][held]), None)[0][held]
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    head = LogisticRegression(C=1e-3, max_iter=500).fit((x_train - mean) / std, d["y"][train])
    full = np.zeros((held.sum(), 3)); full[:, head.classes_.astype(int)] = head.predict_proba((x_held - mean) / std)
    return full


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    train, held = d["subject"] != args.heldout, d["subject"] == args.heldout
    if not held.any():
        raise ValueError(f"subject {args.heldout} is absent")
    cov_prob = covariance_prob(d, train, held)
    temp_prob = temporal_prob(raw[train], d["y"][train], d["subject"][train], raw[held], args.epochs, 53)
    probabilities = {"covariance": cov_prob, "temporal": temp_prob,
                     "blend_25_temporal": .75 * cov_prob + .25 * temp_prob,
                     "blend_50_temporal": .50 * cov_prob + .50 * temp_prob,
                     "blend_75_temporal": .25 * cov_prob + .75 * temp_prob}
    rows = []
    for name, probability in probabilities.items():
        prediction = probability.argmax(1)
        rows.append(dict(variant=name, heldout_subject=args.heldout, epochs=args.epochs,
                         cell_mean=cell_mean(d["y"][held], prediction, d["stream"][held], d["context"][held]),
                         balanced_accuracy=balanced_accuracy_score(d["y"][held], prediction)))
    result = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(result.to_string(index=False), flush=True)
    print(json.dumps({"heldout": args.heldout, "n_source": int(train.sum()), "n_heldout": int(held.sum())}))


if __name__ == "__main__":
    main()
