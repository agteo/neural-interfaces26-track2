"""NB-065: save per-fold probabilities for a diverse-learner fusion screen."""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import DEV, featurize, log_cov_all  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb053_temporal_covariance_pilot import covariance_prob, load_joined  # noqa: E402
from run_nb054_multiscale_temporal_cv import temporal_prob  # noqa: E402

COV_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
RAW_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-053/raw_dev.npz"
OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-065"
SEED_OFFSETS = (0, 17, 34)


class ShallowNet(nn.Module):
    def __init__(self, n_chans):
        super().__init__()
        self.temporal = nn.Conv2d(1, 20, (1, 25), padding=(0, 12), bias=False)
        self.spatial = nn.Conv2d(20, 20, (n_chans, 1), bias=False)
        self.bn = nn.BatchNorm2d(20)
        self.pool = nn.AvgPool2d((1, 60), stride=(1, 15))
        self.drop = nn.Dropout(0.5)
        self.head = nn.LazyLinear(3)

    def forward(self, x):
        x = x - x.mean(-1, keepdim=True)
        x = x / x.std(-1, keepdim=True).clamp_min(1e-6)
        x = self.bn(self.spatial(self.temporal(x[:, None])))
        x = torch.log(self.pool(x ** 2).clamp_min(1e-6))
        return self.head(self.drop(x.flatten(1)))


def shallow_prob(x_train, y_train, subject_train, x_test, epochs, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device(DEV)
    model = ShallowNet(x_train.shape[1]).to(device)
    model(torch.from_numpy(x_train[:2]).to(device))  # materialize lazy layer
    weights = group_weights(subject_train).astype(np.float32)
    data = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.int64)),
                         torch.from_numpy(weights))
    loader = DataLoader(data, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    model.train()
    for _ in range(epochs):
        for xb, yb, wb in loader:
            loss = (nn.functional.cross_entropy(model(xb.to(device)), yb.to(device), reduction="none")
                    * wb.to(device)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(x_test), 128):
            out.append(torch.softmax(model(torch.from_numpy(x_test[s:s + 128]).to(device)), 1).cpu().numpy())
    return np.concatenate(out)


def balanced_cov_prob(d, train, held):
    logc = torch.as_tensor(log_cov_all(d["cov"]), dtype=torch.float64, device=DEV)
    cov = torch.as_tensor(d["cov"], dtype=torch.float64, device=DEV)
    ref = logc[train].mean(0)
    xt = featurize(logc, cov, d["stream"], ref, np.unique(d["stream"][train]), None)[0][train]
    xh = featurize(logc, cov, d["stream"], ref, np.unique(d["stream"][held]), None)[0][held]
    mean, std = xt.mean(0), xt.std(0) + 1e-6
    head = LogisticRegression(C=1e-3, max_iter=500).fit(
        (xt - mean) / std, d["y"][train], sample_weight=group_weights(d["subject"][train]))
    full = np.zeros((held.sum(), 3)); full[:, head.classes_.astype(int)] = head.predict_proba((xh - mean) / std)
    return full


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", default="all")
    p.add_argument("--epochs", type=int, default=45)
    p.add_argument("--out-dir", default=str(OUT_DIR))
    a = p.parse_args()
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    avail = np.unique(d["subject"])
    subjects = avail if a.subjects == "all" else np.array([int(x) for x in a.subjects.split(",")])
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for h in subjects:
        path = out_dir / f"probs_subject_{h}.npz"
        if path.exists():
            print("skip", h, flush=True); continue
        train, held = d["subject"] != h, d["subject"] == h
        res = dict(cov=covariance_prob(d, train, held), covbal=balanced_cov_prob(d, train, held))
        for i, off in enumerate(SEED_OFFSETS):
            res[f"ms{i}"] = temporal_prob(raw[train], d["y"][train], d["subject"][train], raw[held],
                                          a.epochs, 5400 + int(h) + off)
            res[f"sh{i}"] = shallow_prob(raw[train], d["y"][train], d["subject"][train], raw[held],
                                         a.epochs, 6500 + int(h) + off)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, y=d["y"][held], stream=d["stream"][held], context=d["context"][held], **res)
        os.replace(tmp, path)
        print("done", h, flush=True)


if __name__ == "__main__":
    main()
