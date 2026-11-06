"""NB-058: label-free causal temporal-logit centering with covariance fusion."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import DEV, cell_mean  # noqa: E402
from run_nb053_temporal_covariance_pilot import covariance_prob, load_joined  # noqa: E402
from run_nb054_multiscale_temporal_cv import MultiScaleTemporalNet  # noqa: E402

COV_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
RAW_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-053/raw_dev.npz"
OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-058"
N0 = 30


def train_and_logits(x_train, y_train, subject_train, x_query, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device(DEV)
    model = MultiScaleTemporalNet(x_train.shape[1]).to(device)
    values, counts = np.unique(subject_train, return_counts=True)
    scale = {int(v): len(subject_train) / (len(values) * n) for v, n in zip(values, counts)}
    weights = np.array([scale[int(s)] for s in subject_train], dtype=np.float32)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.int64)),
                                      torch.from_numpy(weights)), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-3)
    model.train()
    for _ in range(45):
        for xb, yb, wb in loader:
            loss = (nn.functional.cross_entropy(model(xb.to(device)), yb.to(device), reduction="none") * wb.to(device)).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    model.eval(); values = []
    with torch.no_grad():
        for start in range(0, len(x_query), 128):
            values.append(model(torch.from_numpy(x_query[start:start + 128]).to(device)).cpu().numpy())
    return np.concatenate(values)


def causal_center(logits, stream, source_mean, gamma):
    """Current-plus-past logit centering, reset at every stream boundary."""
    out = np.empty_like(logits)
    for value in np.unique(stream):
        idx = np.flatnonzero(stream == value)
        running = np.zeros(3, dtype=np.float64)
        for t, row in enumerate(idx, start=1):
            running += logits[row]
            target_mean = running / (N0 + t) + source_mean * N0 / (N0 + t)
            out[row] = logits[row] - gamma * (target_mean - source_mean)
    return out


def softmax(logits):
    value = logits - logits.max(1, keepdims=True)
    value = np.exp(value)
    return value / value.sum(1, keepdims=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", default="all")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    available = np.unique(d["subject"])
    subjects = available if args.subjects == "all" else np.array([int(x) for x in args.subjects.split(",")])
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for heldout in subjects:
        train, held = d["subject"] != heldout, d["subject"] == heldout
        cov = covariance_prob(d, train, held)
        source_logits = train_and_logits(raw[train], d["y"][train], d["subject"][train], raw[train], 5800 + int(heldout))
        held_logits = train_and_logits(raw[train], d["y"][train], d["subject"][train], raw[held], 5800 + int(heldout))
        # The repeated deterministic fit above is intentionally avoided below by
        # using the same seed/model path; this screen compares adaptation only.
        source_mean = source_logits.mean(0)
        probs = {"nb054_blend": .65 * cov + .35 * softmax(held_logits)}
        for gamma in (.25, .50, 1.0):
            probs[f"center_gamma_{gamma:g}"] = .65 * cov + .35 * softmax(causal_center(held_logits, d["stream"][held], source_mean, gamma))
        rows = []
        for name, prob in probs.items():
            pred = prob.argmax(1)
            rows.append(dict(variant=name, heldout_subject=int(heldout),
                             cell_mean=cell_mean(d["y"][held], pred, d["stream"][held], d["context"][held]),
                             balanced_accuracy=balanced_accuracy_score(d["y"][held], pred)))
        pd.DataFrame(rows).to_csv(out_dir / f"subject_{heldout}.csv", index=False)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
