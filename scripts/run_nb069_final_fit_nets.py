"""NB-069: fit the 12 frozen NB-067 networks on all labelled public EEG.

3 seeds x {multiscale temporal, Shallow, wide Shallow, FBCNet-style}.  The
hyper-parameters mirror the LOSO runs.  Saves one dict of state_dicts.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb054_multiscale_temporal_cv import MultiScaleTemporalNet  # noqa: E402
from run_nb065_diverse_fusion_cv import ShallowNet  # noqa: E402
from run_nb067_bandpower_diversity_cv import FBNet, WideShallow  # noqa: E402

CACHE = ROOT / "tracks/bci_decoding/outputs/NB-056/raw_all.npz"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-069/nets.pt"
SEED_OFFSETS = (0, 17, 34)
SPECS = {"ms": (MultiScaleTemporalNet, 3e-3, 9100), "sh": (ShallowNet, 1e-2, 9200),
         "shB": (WideShallow, 1e-2, 9300), "fb": (FBNet, 1e-2, 9400)}


def train(cls, wd, seed, x, y, subject, epochs, device):
    torch.manual_seed(seed); np.random.seed(seed)
    model = cls(x.shape[1]).to(device)
    model(torch.from_numpy(x[:2]).to(device))
    w = group_weights(subject).astype(np.float32)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(w)),
                        batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
    model.train()
    for _ in range(epochs):
        for xb, yb, wb in loader:
            loss = (nn.functional.cross_entropy(model(xb.to(device)), yb.to(device), reduction="none") * wb.to(device)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(torch.from_numpy(x[i:i + 128]).to(device)).argmax(1).cpu() for i in range(0, len(x), 128)]).numpy()
    return {k: v.cpu() for k, v in model.state_dict().items()}, float((pred == y).mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--out", default=str(OUT)); a = ap.parse_args()
    z = np.load(CACHE); splits = ("train", "val", "test")
    x = np.concatenate([z[f"{s}_x"] for s in splits]).astype(np.float32)
    y = np.concatenate([z[f"{s}_y"] for s in splits]).astype(np.int64)
    subject = np.concatenate([z[f"{s}_subject"] for s in splits])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    nets, acc = {}, {}
    part_dir = out.parent / "parts"; part_dir.mkdir(exist_ok=True)
    for name, (cls, wd, base) in SPECS.items():
        for i, off in enumerate(SEED_OFFSETS):
            key, part = f"{name}{i}", part_dir / f"{name}{i}.pt"
            if part.exists():  # resume after an interruption
                saved = torch.load(part, map_location="cpu", weights_only=True)
                nets[key], acc[key] = saved["state"], float(saved["acc"])
            else:
                nets[key], acc[key] = train(cls, wd, base + off, x, y, subject, a.epochs, device)
                tmp_part = part.with_suffix(".tmp"); torch.save({"state": nets[key], "acc": acc[key]}, tmp_part)
                os.replace(tmp_part, part)
            print(name, i, f"train acc {acc[key]:.4f}", flush=True)
    tmp = out.with_suffix(".tmp"); torch.save({"nets": nets, "epochs": a.epochs, "n_windows": len(x)}, tmp); os.replace(tmp, out)
    out.with_suffix(".json").write_text(json.dumps({"train_accuracy": acc, "n_windows": len(x)}, indent=2) + "\n")
    print("saved", out)


if __name__ == "__main__":
    main()
