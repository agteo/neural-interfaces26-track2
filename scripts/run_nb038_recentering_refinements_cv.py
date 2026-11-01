"""NB-038: bounded refinements of the NB-036/037 re-centering model (LOSO only).

Same data, folds, causal pipeline and metric as NB-036; only the pre-declared
knobs below change.  The public test split is deliberately NOT scored here: it
has been read by NB-036 and NB-037 and must not select anything further.

    base      n0=30, all 7 bands, LR C=1e-3        (= NB-036 ai_causal_n30)
    n10, n5   smaller training prior
    b6_n30    drop the 45-70 Hz band
    b6_n10    PRIMARY (pre-declared): n0=10 and no 45-70 Hz band, C=1e-3
    c3e-4, c3e-3   head regularization under re-centering

Besides LOSO cell-mean it reports plain accuracy of the first 20 windows of each
session versus the rest (pooled over the LOSO predictions), to show how quickly
adaptation pays off.  Resumable; the CSV is replaced atomically per variant.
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
from run_nb034_convex_head_cv import DEV, cell_mean, fit_predict  # noqa: E402
from run_nb036_session_recentering_cv import (  # noqa: E402
    featurize, load, log_cov_all)

OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-038"
CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
EARLY = 20  # windows

ALL7, NO_45_70 = list(range(7)), list(range(6))
# name -> (n0, bands, C)
VARIANTS = {
    "base": (30, ALL7, 1e-3),
    "n10": (10, ALL7, 1e-3),
    "n5": (5, ALL7, 1e-3),
    "b6_n30": (30, NO_45_70, 1e-3),
    "b6_n10": (10, NO_45_70, 1e-3),   # pre-declared primary
    "c3e-4": (30, ALL7, 3e-4),
    "c3e-3": (30, ALL7, 3e-3),
}
PRIMARY = "b6_n10"


def position_in_session(stream):
    pos = np.zeros(len(stream), dtype=np.int64)
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s)  # acquisition order
        pos[idx] = np.arange(len(idx))
    return pos


def summarize(csv_path):
    d = pd.read_csv(csv_path)
    if "base" not in set(d.variant):
        print("no base row yet")
        return
    base = np.array(json.loads(d[d.variant == "base"].fold_scores.iloc[0]))
    print(f"{'variant':8s} {'n0':>3s} {'bands':>5s} {'C':>7s} {'LOSO':>7s} {'sd':>6s} "
          f"{'dPaired':>8s} {'SE':>6s} {'folds+':>6s} {'acc<20':>7s} {'acc>=20':>8s}")
    for _, r in d.iterrows():
        f = np.array(json.loads(r.fold_scores))
        diff = f - base
        se = diff.std(ddof=1) / np.sqrt(len(diff)) if r.variant != "base" else 0.0
        print(f"{r.variant:8s} {r.n0:3d} {r.n_bands:5d} {r.C:7.0e} {r.loso_cell_mean:7.4f} "
              f"{r.loso_sd:6.3f} {diff.mean():+8.4f} {se:6.3f} "
              f"{int((diff > 0).sum()):>3d}/{len(diff)} {r.acc_early:7.4f} {r.acc_late:8.4f}")
    print(f"primary (pre-declared): {PRIMARY}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--out", default=str(OUT_DIR / "results_nb038.csv"))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    out_path = Path(args.out)
    if args.summary_only:
        summarize(out_path)
        return

    dev, _ = load(args.cache)  # test windows are not used in NB-038
    subjects = np.unique(dev["subject"])
    pos = position_in_session(dev["stream"])
    logc = log_cov_all(dev["cov"])
    print("dev subjects", subjects.tolist(), "windows", len(dev["y"]), flush=True)

    rows = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    done = {r["variant"] for r in rows}
    if done:
        print(f"[resume] {sorted(done)} already in {out_path}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for name in args.variants.split(","):
        if name in done:
            continue
        n0, bands, c = VARIANTS[name]
        head = f"lr:{c}"
        cov_b, logc_b = dev["cov"][:, bands], logc[:, bands]
        t0 = time.time()
        pred = np.zeros_like(dev["y"])
        fold_scores = []
        for s in subjects:
            tr, ho = dev["subject"] != s, dev["subject"] == s
            m_train = torch.as_tensor(logc_b[tr].astype(np.float64).mean(0), device=DEV)
            Xtr = featurize("ai", n0, logc_b, cov_b, dev["stream"], m_train,
                            np.unique(dev["stream"][tr]))[tr]
            Xho = featurize("ai", n0, logc_b, cov_b, dev["stream"], m_train,
                            np.unique(dev["stream"][ho]))[ho]
            pred[ho] = fit_predict(head, 0, Xtr, dev["y"][tr], Xho)
            fold_scores.append(cell_mean(dev["y"][ho], pred[ho],
                                         dev["stream"][ho], dev["context"][ho]))
        hit = pred == dev["y"]
        row = dict(variant=name, n0=n0, n_bands=len(bands), C=c,
                   loso_cell_mean=float(np.mean(fold_scores)),
                   loso_sd=float(np.std(fold_scores, ddof=1)),
                   loso_pooled_cells=cell_mean(dev["y"], pred, dev["stream"], dev["context"]),
                   acc_early=float(hit[pos < EARLY].mean()),
                   acc_late=float(hit[pos >= EARLY].mean()),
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
