"""NB-034/035: leave-one-subject-out CV of convex heads on cached OAS covariances.

Development protocol: LOSO over the 8 train+val subjects, scored with the
official cell-mean balanced accuracy (cells = stream x context).  The public
test split (2 subjects) is touched once per config, as an untouched check, by
fitting on all 8 development subjects.  Requires ``cache_oas_covariances.py``.
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark_utils.metrics import balanced_accuracy, group_scores  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- geometry
def _eig_fn(covs, fn):
    """Apply ``fn`` to eigenvalues of batched SPD matrices (float64, torch)."""
    vals, vecs = torch.linalg.eigh(covs)
    return (vecs * fn(vals).unsqueeze(-2)) @ vecs.transpose(-1, -2)


def upper(mats):
    n = mats.shape[-1]
    r, c = torch.triu_indices(n, n)
    scale = torch.where(r == c, 1.0, 2.0 ** 0.5).to(mats)
    return mats[..., r, c] * scale


def logeuclid(cov):
    """(N, B, C, C) -> (N, B * C(C+1)/2) log-Euclidean features."""
    cov = torch.as_tensor(cov, dtype=torch.float64, device=DEV)
    return upper(_eig_fn(cov, torch.log)).flatten(1).cpu().numpy()


def riemann_mean(cov, iters=10):
    """Affine-invariant (Karcher) mean per band. cov: (N, B, C, C) torch."""
    ref = cov.mean(0)
    for _ in range(iters):
        isq = _eig_fn(ref, lambda v: v.rsqrt())
        sq = _eig_fn(ref, torch.sqrt)
        mean_log = _eig_fn(isq.unsqueeze(0) @ cov @ isq.unsqueeze(0), torch.log).mean(0)
        ref = sq @ _eig_fn(mean_log, torch.exp) @ sq
    return ref


def tangent(cov, ref_isq):
    cov = torch.as_tensor(cov, dtype=torch.float64, device=DEV)
    white = ref_isq.unsqueeze(0) @ cov @ ref_isq.unsqueeze(0)
    return upper(_eig_fn(white, torch.log)).flatten(1).cpu().numpy()


# ---------------------------------------------------------------- heads
def make_head(name):
    kind, _, arg = name.partition(":")
    if kind == "lr":
        return LogisticRegression(C=float(arg), max_iter=500)
    if kind == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=float(arg) if arg != "auto" else "auto")
    raise ValueError(name)


def fit_predict(head_name, pca_k, Xtr, ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    if pca_k:
        pca = PCA(n_components=pca_k, random_state=0).fit(Xtr)
        Xtr, Xte = pca.transform(Xtr), pca.transform(Xte)
    return make_head(head_name).fit(Xtr, ytr).predict(Xte)


def cell_mean(y, p, stream, context):
    cells = np.stack([stream, context], 1)
    return float(group_scores(balanced_accuracy, y, p, cells).mean())


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / "tracks/bci_decoding/outputs/NB-034/oas_cov.npz"))
    ap.add_argument("--out", default=str(ROOT / "tracks/bci_decoding/outputs/NB-034/results_nb034.csv"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--bands", default="all7", help="comma list of band sets")
    ap.add_argument("--heads", default="lr:0.0003,lr:0.001,lr:0.003,lr:0.01,lr:0.1,lda:auto")
    ap.add_argument("--pcas", default="0,64")
    args = ap.parse_args()

    z = np.load(args.cache)
    dev_cov = np.concatenate([z["train_cov"], z["val_cov"]])
    g = {k: np.concatenate([z[f"train_{k}"], z[f"val_{k}"]])
         for k in ("y", "subject", "stream", "context")}
    te_cov = z["test_cov"]
    te = {k: z[f"test_{k}"] for k in ("y", "subject", "stream", "context")}
    subjects = np.unique(g["subject"])
    print("dev subjects", subjects.tolist(), "windows", len(g["y"]),
          "class balance", np.bincount(g["y"]).tolist(), flush=True)

    bands_all = list(range(dev_cov.shape[1]))
    band_sets = {"all7": bands_all, "no_45_70": bands_all[:6], "no_1_4": bands_all[1:]}
    reps = ["logeuc", "tangent"]
    heads = args.heads.split(",")
    pcas = [int(k) for k in args.pcas.split(",")]
    band_sets = {k: band_sets[k] for k in args.bands.split(",")}
    if args.quick:
        band_sets, heads, pcas = {"all7": bands_all}, ["lr:0.003"], [0]

    # Resume: configs already in the CSV are skipped, so a reboot loses at most
    # the config that was running.  The CSV is replaced atomically.
    out_path = Path(args.out)
    rows = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    done = {(r["bands"], r["rep"], r["head"], int(r["pca"])) for r in rows}
    if done:
        print(f"[resume] {len(done)} configs already in {out_path}", flush=True)
    todo = lambda b, r: [(h, k) for h, k in itertools.product(heads, pcas)
                         if not (h.startswith("lda") and k == 0)
                         and (b, r, h, k) not in done]
    for bname, bands in band_sets.items():
        dev_b, te_b = dev_cov[:, bands], te_cov[:, bands]
        feats_le = {"dev": logeuclid(dev_b), "te": logeuclid(te_b)}
        for rep in reps:
            if not todo(bname, rep):
                continue  # nothing left: skip the expensive feature build
            # per-fold features (tangent reference is fit on training subjects only)
            folds = []
            for s in subjects:
                tr, ho = g["subject"] != s, g["subject"] == s
                if rep == "logeuc":
                    Xtr, Xho = feats_le["dev"][tr], feats_le["dev"][ho]
                else:
                    ref = riemann_mean(torch.as_tensor(dev_b[tr], dtype=torch.float64, device=DEV))
                    isq = _eig_fn(ref, lambda v: v.rsqrt())
                    Xtr, Xho = tangent(dev_b[tr], isq), tangent(dev_b[ho], isq)
                folds.append((tr, ho, Xtr, Xho))
            if rep == "logeuc":
                Xdev_all, Xte_all = feats_le["dev"], feats_le["te"]
            else:
                ref = riemann_mean(torch.as_tensor(dev_b, dtype=torch.float64, device=DEV))
                isq = _eig_fn(ref, lambda v: v.rsqrt())
                Xdev_all, Xte_all = tangent(dev_b, isq), tangent(te_b, isq)

            for head, k in todo(bname, rep):  # LDA needs PCA (6k dims, <2k samples)
                t0 = time.time()
                pred = np.zeros_like(g["y"])
                fold_scores = []
                for tr, ho, Xtr, Xho in folds:
                    pred[ho] = fit_predict(head, k, Xtr, g["y"][tr], Xho)
                    fold_scores.append(cell_mean(g["y"][ho], pred[ho],
                                                 g["stream"][ho], g["context"][ho]))
                p_te = fit_predict(head, k, Xdev_all, g["y"], Xte_all)
                row = dict(bands=bname, rep=rep, head=head, pca=k,
                           loso_cell_mean=float(np.mean(fold_scores)),
                           loso_sd=float(np.std(fold_scores, ddof=1)),
                           loso_pooled_cells=cell_mean(g["y"], pred, g["stream"], g["context"]),
                           public_test_cell_mean=cell_mean(te["y"], p_te, te["stream"], te["context"]),
                           fold_scores=json.dumps([round(x, 4) for x in fold_scores]),
                           seconds=round(time.time() - t0, 1))
                rows.append(row)
                print({k_: (round(v, 4) if isinstance(v, float) else v)
                       for k_, v in row.items() if k_ != "fold_scores"}, flush=True)
                tmp = out_path.with_suffix(".tmp")
                pd.DataFrame(rows).to_csv(tmp, index=False)
                tmp.replace(out_path)


if __name__ == "__main__":
    main()
