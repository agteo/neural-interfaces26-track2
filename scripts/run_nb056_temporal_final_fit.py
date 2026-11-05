"""NB-056: fit the frozen NB-054 temporal branch on all labelled public EEG."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb054_multiscale_temporal_cv import MultiScaleTemporalNet  # noqa: E402

CACHE = ROOT / "tracks/bci_decoding/outputs/NB-056/raw_all.npz"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-056/temporal_weights.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(CACHE))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()
    z = np.load(args.cache)
    required = ("train", "val", "test")
    missing = [split for split in required if f"{split}_x" not in z]
    if missing:
        raise ValueError(f"cache is not all-public; missing {missing}")
    x = np.concatenate([z[f"{split}_x"] for split in required]).astype(np.float32)
    y = np.concatenate([z[f"{split}_y"] for split in required]).astype(np.int64)
    subject = np.concatenate([z[f"{split}_subject"] for split in required])
    torch.manual_seed(5600); np.random.seed(5600)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiScaleTemporalNet(x.shape[1]).to(device)
    values, counts = np.unique(subject, return_counts=True)
    by_subject = {int(value): len(subject) / (len(values) * count)
                  for value, count in zip(values, counts)}
    weights = np.array([by_subject[int(value)] for value in subject], dtype=np.float32)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y),
                                      torch.from_numpy(weights)), batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(5600))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-3)
    model.train()
    for _ in range(args.epochs):
        for xb, yb, wb in loader:
            loss = (nn.functional.cross_entropy(model(xb.to(device)), yb.to(device), reduction="none")
                    * wb.to(device)).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(torch.from_numpy(x[i:i + 128]).to(device)).argmax(1).cpu()
                          for i in range(0, len(x), 128)]).numpy()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "seed": 5600, "epochs": args.epochs,
                "n_windows": len(x), "subjects": values.tolist()}, out)
    manifest = out.with_suffix(".json")
    manifest.write_text(json.dumps({"architecture": "multiscale_temporal_v1", "kernels": [15, 51, 101],
                                    "temporal_probability_weight": 0.35, "covariance_probability_weight": 0.65,
                                    "epochs": args.epochs, "n_windows": len(x),
                                    "train_accuracy": float((pred == y).mean())}, indent=2) + "\n")
    print(f"saved {out}; all-public train accuracy {(pred == y).mean():.4f}")


if __name__ == "__main__":
    main()
