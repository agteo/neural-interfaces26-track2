"""NB-054: multi-scale temporal-CNN plus causal-covariance LOSO screen.

Unlike NB-053's single temporal filter bank, this model learns short, medium,
and long per-channel filters before a shared spatial mixer.  It is stateless at
inference and only reads the development caches.
"""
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

COV_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
RAW_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-053/raw_dev.npz"
OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-054"


class MultiScaleTemporalNet(nn.Module):
    """Window-local multi-resolution temporal features with spatial mixing."""
    def __init__(self, n_chans):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(n_chans, n_chans, kernel, padding=kernel // 2,
                          groups=n_chans, bias=False),
                nn.Conv1d(n_chans, 16, 1, bias=False),
                nn.GroupNorm(4, 16), nn.ELU(), nn.AvgPool1d(4),
            ) for kernel in (15, 51, 101)
        ])
        self.mixer = nn.Sequential(
            nn.Conv1d(48, 32, 1, bias=False), nn.GroupNorm(8, 32), nn.ELU(),
            nn.Dropout(0.20), nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(32, 3)

    def forward(self, x):
        x = x - x.mean(-1, keepdim=True)
        x = x / x.std(-1, keepdim=True).clamp_min(1e-6)
        return self.head(self.mixer(torch.cat([branch(x) for branch in self.branches], 1)).squeeze(-1))


def temporal_prob(x_train, y_train, subject_train, x_test, epochs, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device(DEV)
    model = MultiScaleTemporalNet(x_train.shape[1]).to(device)
    subjects, counts = np.unique(subject_train, return_counts=True)
    by_subject = {int(s): len(subject_train) / (len(subjects) * n)
                  for s, n in zip(subjects, counts)}
    weights = np.array([by_subject[int(s)] for s in subject_train], dtype=np.float32)
    data = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.int64)),
                         torch.from_numpy(weights))
    loader = DataLoader(data, batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-3)
    model.train()
    for _ in range(epochs):
        for xb, yb, wb in loader:
            loss = (nn.functional.cross_entropy(model(xb.to(device)), yb.to(device), reduction="none")
                    * wb.to(device)).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    model.eval(); output = []
    with torch.no_grad():
        for start in range(0, len(x_test), 128):
            output.append(torch.softmax(model(torch.from_numpy(x_test[start:start + 128]).to(device)), 1).cpu().numpy())
    return np.concatenate(output)


def run_fold(d, raw, heldout, epochs):
    train, held = d["subject"] != heldout, d["subject"] == heldout
    cov = covariance_prob(d, train, held)
    temporal = temporal_prob(raw[train], d["y"][train], d["subject"][train], raw[held], epochs, 5400 + int(heldout))
    probs = {"covariance": cov, "multiscale_temporal": temporal,
             "blend_15_temporal": .85 * cov + .15 * temporal,
             "blend_25_temporal": .75 * cov + .25 * temporal,
             "blend_35_temporal": .65 * cov + .35 * temporal}
    rows = []
    for name, probability in probs.items():
        prediction = probability.argmax(1)
        rows.append(dict(variant=name, heldout_subject=int(heldout), epochs=epochs,
                         cell_mean=cell_mean(d["y"][held], prediction, d["stream"][held], d["context"][held]),
                         balanced_accuracy=balanced_accuracy_score(d["y"][held], prediction)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", default="all")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    available = np.unique(d["subject"])
    subjects = available if args.subjects == "all" else np.array([int(x) for x in args.subjects.split(",")])
    if not np.isin(subjects, available).all():
        raise ValueError(f"subjects must be within {available.tolist()}")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for heldout in subjects:
        output = out_dir / f"subject_{heldout}.csv"
        rows = run_fold(d, raw, heldout, args.epochs)
        pd.DataFrame(rows).to_csv(output, index=False)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
    files = list(out_dir.glob("subject_*.csv"))
    if len(files) == len(available):
        result = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
        pivot = result.pivot(index="heldout_subject", columns="variant", values="cell_mean")
        summary = pd.DataFrame({"loso_cell_mean": pivot.mean(),
                                "delta_vs_covariance": pivot.mean() - pivot["covariance"],
                                "folds_improved": (pivot.sub(pivot["covariance"], axis=0) > 0).sum()})
        summary.to_csv(out_dir / "summary.csv")
        print(summary.sort_values("loso_cell_mean", ascending=False).to_string(), flush=True)


if __name__ == "__main__":
    main()
