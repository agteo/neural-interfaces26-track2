"""NB-036: label-free causal Riemannian re-centering within a session (LOSO CV).

Every window of a session is re-centred on a running reference built only from
that session's windows up to and including the current one, blended with the
training mean through ``n0`` pseudo-windows.  Training sessions are processed
by the identical causal pipeline, in acquisition order.  Oracle variants
(whole-session reference) are non-causal diagnostics and are never submittable.

Reference at window ``t`` (log-Euclidean running mean, matrix-log domain)::

    m_t = (n0 * m_train + sum_{s<=t} log C_s) / (n0 + t)

    le_*: feature = upper(log C_t - m_t)                (tangent coordinates)
    ai_*: feature = upper(log(W_t C_t W_t)), W_t = exp(-m_t / 2)   (whitening)

Protocol, metric, head and folds are those of NB-034/035 (LOSO over the 8
train+val subjects, LR C=1e-3, no PCA, all 7 bands).  Requires a cache with
``{split}_run`` (``cache_oas_covariances.py``).  Resumable: finished variants
in the output CSV are skipped.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_nb034_convex_head_cv import (  # noqa: E402
    DEV, _eig_fn, cell_mean, fit_predict, upper)

OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-036"
HEAD = "lr:0.001"

# name -> (mode, n0).  mode: none | le | ai | ai_static | le_oracle | ai_oracle
VARIANTS = {
    "none": ("none", 0),
    "le_causal_n10": ("le", 10),
    "le_causal_n30": ("le", 30),
    "ai_causal_n10": ("ai", 10),
    "ai_causal_n30": ("ai", 30),   # pre-declared primary
    "ai_static": ("ai_static", 0),
    "le_oracle": ("le_oracle", 0),
    "ai_oracle": ("ai_oracle", 0),
}
PRIMARY = "ai_causal_n30"
CAUSAL = {"none", "ai_static"} | {k for k in VARIANTS if "causal" in k}


def matrix_log(c):
    return _eig_fn(c, torch.log)


def session_features(mode, n0, logc, cov, m_train):
    """Features of one session, windows in acquisition order.

    logc, cov: (n, B, C, C) float64 torch; m_train: (B, C, C).
    """
    n = logc.shape[0]
    if mode == "none":
        return upper(logc).flatten(1)
    if mode in ("le_oracle", "ai_oracle"):
        m = logc.mean(0, keepdim=True).expand_as(logc)
    elif mode == "ai_static":
        m = m_train.unsqueeze(0).expand_as(logc)
    else:  # causal running reference, current window included
        t = torch.arange(1, n + 1, device=logc.device, dtype=logc.dtype)
        m = (n0 * m_train.unsqueeze(0) + logc.cumsum(0)) / (n0 + t).view(-1, 1, 1, 1)
    if mode.startswith("le"):
        return upper(logc - m).flatten(1)
    white = _eig_fn(m, lambda v: torch.exp(-v / 2))
    return upper(matrix_log(white @ cov @ white)).flatten(1)


def featurize(mode, n0, logc, cov, stream, m_train, streams):
    """Features for the windows of ``streams`` (rows kept in ``logc`` order)."""
    parts, rows = [], []
    for s in streams:
        idx = np.flatnonzero(stream == s)  # already in acquisition order
        f = session_features(
            mode, n0,
            torch.as_tensor(logc[idx], dtype=torch.float64, device=DEV),
            torch.as_tensor(cov[idx], dtype=torch.float64, device=DEV), m_train)
        parts.append(f.cpu().numpy())
        rows.append(idx)
    rows = np.concatenate(rows)
    out = np.empty((len(logc), parts[0].shape[1]))
    out[rows] = np.concatenate(parts)
    return out


def acquisition_sort(d):
    order = np.lexsort((d["onset"], d["run"], d["stream"]))
    return {k: v[order] for k, v in d.items()}


def check_split_order(z, split):
    """The loaders give val/test in acquisition order: our (run, onset) must agree."""
    for s in np.unique(z[f"{split}_stream"]):
        m = z[f"{split}_stream"] == s
        key = z[f"{split}_run"][m] * 1e6 + z[f"{split}_onset"][m]
        assert np.all(np.diff(key) >= 0), f"{split} stream {s} not in run order"


def load(path):
    z = np.load(path)
    for split in ("val", "test"):
        check_split_order(z, split)
    keys = ("cov", "y", "subject", "stream", "context", "onset", "run")
    dev = {k: np.concatenate([z[f"train_{k}"], z[f"val_{k}"]]) for k in keys}
    test = {k: z[f"test_{k}"] for k in keys}
    return acquisition_sort(dev), acquisition_sort(test)


def balance_audit(d, name):
    print(f"[balance] {name}: windows per class within each session")
    for s in np.unique(d["stream"]):
        c = np.bincount(d["y"][d["stream"] == s], minlength=3)
        print(f"  stream {s} subject {int(d['subject'][d['stream'] == s][0])}: "
              f"{c.tolist()} (max deviation {int(c.max() - c.min())})")


def log_cov_all(cov):
    out = np.empty(cov.shape, dtype=np.float32)
    for i in range(0, len(cov), 256):
        c = torch.as_tensor(cov[i:i + 256], dtype=torch.float64, device=DEV)
        out[i:i + 256] = matrix_log(c).cpu().numpy()
    return out


def summarize(csv_path):
    d = pd.read_csv(csv_path)
    if "none" not in set(d.variant):
        print("no baseline row yet")
        return
    base = np.array(json.loads(d[d.variant == "none"].fold_scores.iloc[0]))
    print(f"{'variant':16s} {'LOSO':>7s} {'sd':>6s} {'dPaired':>8s} {'SE':>6s} "
          f"{'folds+':>6s} {'public':>7s}")
    for _, r in d.iterrows():
        f = np.array(json.loads(r.fold_scores))
        diff = f - base
        se = diff.std(ddof=1) / np.sqrt(len(diff)) if r.variant != "none" else 0.0
        print(f"{r.variant:16s} {r.loso_cell_mean:7.4f} {r.loso_sd:6.3f} "
              f"{diff.mean():+8.4f} {se:6.3f} {int((diff > 0).sum()):>3d}/{len(diff)} "
              f"{r.public_test_cell_mean:7.4f}")
    print(f"primary (pre-declared): {PRIMARY}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(OUT_DIR / "oas_cov_run.npz"))
    ap.add_argument("--out", default=str(OUT_DIR / "results_nb036.csv"))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    out_path = Path(args.out)
    if args.summary_only:
        summarize(out_path)
        return

    dev, test = load(args.cache)
    balance_audit(dev, "development")
    subjects = np.unique(dev["subject"])
    print("dev subjects", subjects.tolist(), "windows", len(dev["y"]), flush=True)
    logc_dev, logc_te = log_cov_all(dev["cov"]), log_cov_all(test["cov"])

    rows = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    done = {r["variant"] for r in rows}
    if done:
        print(f"[resume] {sorted(done)} already in {out_path}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dev_streams = np.unique(dev["stream"])
    te_streams = np.unique(test["stream"])
    for name in args.variants.split(","):
        if name in done:
            continue
        mode, n0 = VARIANTS[name]
        t0 = time.time()
        pred = np.zeros_like(dev["y"])
        fold_scores = []
        for s in subjects:
            tr, ho = dev["subject"] != s, dev["subject"] == s
            m_train = torch.as_tensor(logc_dev[tr].astype(np.float64).mean(0), device=DEV)
            tr_streams = np.unique(dev["stream"][tr])
            ho_streams = np.unique(dev["stream"][ho])
            Xtr = featurize(mode, n0, logc_dev, dev["cov"], dev["stream"], m_train, tr_streams)[tr]
            Xho = featurize(mode, n0, logc_dev, dev["cov"], dev["stream"], m_train, ho_streams)[ho]
            pred[ho] = fit_predict(HEAD, 0, Xtr, dev["y"][tr], Xho)
            fold_scores.append(cell_mean(dev["y"][ho], pred[ho],
                                         dev["stream"][ho], dev["context"][ho]))
        m_all = torch.as_tensor(logc_dev.astype(np.float64).mean(0), device=DEV)
        Xdev = featurize(mode, n0, logc_dev, dev["cov"], dev["stream"], m_all, dev_streams)
        Xte = featurize(mode, n0, logc_te, test["cov"], test["stream"], m_all, te_streams)
        p_te = fit_predict(HEAD, 0, Xdev, dev["y"], Xte)
        row = dict(variant=name, mode=mode, n0=n0, causal=name in CAUSAL, head=HEAD,
                   loso_cell_mean=float(np.mean(fold_scores)),
                   loso_sd=float(np.std(fold_scores, ddof=1)),
                   loso_pooled_cells=cell_mean(dev["y"], pred, dev["stream"], dev["context"]),
                   public_test_cell_mean=cell_mean(test["y"], p_te, test["stream"], test["context"]),
                   fold_scores=json.dumps([round(x, 4) for x in fold_scores]),
                   seconds=round(time.time() - t0, 1))
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v)
               for k, v in row.items() if k != "fold_scores"}, flush=True)
        tmp = out_path.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(tmp, index=False)
        tmp.replace(out_path)  # atomic: a freeze cannot leave a partial CSV
    summarize(out_path)


if __name__ == "__main__":
    main()
