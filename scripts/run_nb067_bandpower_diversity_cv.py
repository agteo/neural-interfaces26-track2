"""NB-067: extra band-power-style learners; saves per-fold probabilities."""
import argparse, os, sys
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import DEV  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS  # noqa: E402

OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-067"


def znorm(x):
    x = x - x.mean(-1, keepdim=True)
    return x / x.std(-1, keepdim=True).clamp_min(1e-6)


class WideShallow(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.temporal = nn.Conv2d(1, 40, (1, 51), padding=(0, 25), bias=False)
        self.spatial = nn.Conv2d(40, 40, (c, 1), bias=False)
        self.bn = nn.BatchNorm2d(40)
        self.pool = nn.AvgPool2d((1, 60), stride=(1, 15))
        self.drop = nn.Dropout(0.5); self.head = nn.LazyLinear(3)

    def forward(self, x):
        x = self.bn(self.spatial(self.temporal(znorm(x)[:, None])))
        return self.head(self.drop(torch.log(self.pool(x ** 2).clamp_min(1e-6)).flatten(1)))


class FBNet(nn.Module):
    def __init__(self, c, bands=16, m=4, chunks=4):
        super().__init__()
        self.chunks = chunks
        self.temporal = nn.Conv2d(1, bands, (1, 31), padding=(0, 15), bias=False)
        self.bn1 = nn.BatchNorm2d(bands)
        self.spatial = nn.Conv2d(bands, bands * m, (c, 1), groups=bands, bias=False)
        self.bn2 = nn.BatchNorm2d(bands * m)
        self.drop = nn.Dropout(0.5); self.head = nn.LazyLinear(3)

    def forward(self, x):
        x = self.bn2(self.spatial(self.bn1(self.temporal(znorm(x)[:, None]))))
        x = x.squeeze(2)
        t = x.shape[-1] // self.chunks * self.chunks
        v = x[..., :t].reshape(x.shape[0], x.shape[1], self.chunks, -1).pow(2).mean(-1)
        return self.head(self.drop(torch.log(v.clamp_min(1e-6)).flatten(1)))


def fit_predict(cls, x_train, y_train, subject_train, x_test, epochs, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(DEV); model = cls(x_train.shape[1]).to(dev)
    model(torch.from_numpy(x_train[:2]).to(dev))
    w = group_weights(subject_train).astype(np.float32)
    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.int64)), torch.from_numpy(w))
    loader = DataLoader(ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    model.train()
    for _ in range(epochs):
        for xb, yb, wb in loader:
            loss = (nn.functional.cross_entropy(model(xb.to(dev)), yb.to(dev), reduction="none") * wb.to(dev)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(x_test), 128):
            out.append(torch.softmax(model(torch.from_numpy(x_test[s:s + 128]).to(dev)), 1).cpu().numpy())
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", default="all"); p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--out-dir", default=str(OUT_DIR)); a = p.parse_args()
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    avail = np.unique(d["subject"])
    subjects = avail if a.subjects == "all" else np.array([int(x) for x in a.subjects.split(",")])
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    for h in subjects:
        path = out / f"probs_subject_{h}.npz"
        if path.exists():
            print("skip", h, flush=True); continue
        train, held = d["subject"] != h, d["subject"] == h
        res = {}
        for i, off in enumerate(SEED_OFFSETS):
            res[f"shB{i}"] = fit_predict(WideShallow, raw[train], d["y"][train], d["subject"][train], raw[held], a.epochs, 7600 + int(h) + off)
            res[f"fb{i}"] = fit_predict(FBNet, raw[train], d["y"][train], d["subject"][train], raw[held], a.epochs, 8700 + int(h) + off)
        tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
        print("done", h, flush=True)


if __name__ == "__main__":
    main()
