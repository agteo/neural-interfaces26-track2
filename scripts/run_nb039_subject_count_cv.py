"""NB-039a: does the NB-037 model improve with more training subjects? (LOSO)

For every held-out development subject, train the NB-036/037 pipeline
(affine-invariant causal re-centering, ``n0=30``, all 7 bands, LR C=1e-3) on
k of the other 7 subjects and score the held-out one.  k = 7 is plain LOSO
(= NB-036 ``ai_causal_n30``, 0.5408); k = 6 matches the 6 subjects the deployed
NB-037 model was trained on.  Several random subsets per (held-out, k) are
averaged within a fold before folds are compared.  Public test is not used.

Resumable: finished (held-out, k, draw) rows in the CSV are skipped; the CSV is
replaced atomically after every row.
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
from run_nb036_session_recentering_cv import featurize, load, log_cov_all  # noqa: E402

OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-039"
CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
N0, HEAD = 30, "lr:0.001"
DRAWS = {2: 4, 4: 4, 6: 4, 7: 1}   # random subsets per (held-out, k)


def subsets(heldout, k, others):
    if k == len(others):
        return [tuple(others)]
    rng = np.random.default_rng([39, int(heldout), k])
    chosen = set()
    while len(chosen) < DRAWS[k]:
        chosen.add(tuple(sorted(int(s) for s in rng.choice(others, k, replace=False))))
    return sorted(chosen)


def summarize(csv_path):
    d = pd.read_csv(csv_path)
    fold = d.groupby(["heldout", "k"]).score.mean().unstack("k")  # draws averaged
    print("mean LOSO cell-mean by number of training subjects "
          "(folds with all k present: %d)" % fold.dropna().shape[0])
    full = fold.dropna()
    for k in full.columns:
        diff = full[k] - full[7] if 7 in full.columns else None
        line = f"k={k}: {full[k].mean():.4f}"
        if diff is not None and k != 7:
            se = diff.std(ddof=1) / np.sqrt(len(diff))
            line += f"   vs k=7: {diff.mean():+.4f} (SE {se:.4f}, k=7 better in {int((diff < 0).sum())}/{len(diff)} folds)"
        print(line)
    if 6 in full.columns and 7 in full.columns:
        step = (full[7] - full[6])
        print(f"step 6 -> 7 subjects: {step.mean():+.4f} "
              f"(SE {step.std(ddof=1) / np.sqrt(len(step)):.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--out", default=str(OUT_DIR / "results_nb039_subject_count.csv"))
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    out_path = Path(args.out)
    if args.summary_only:
        summarize(out_path)
        return

    dev, _ = load(args.cache)
    logc = log_cov_all(dev["cov"])
    subjects = np.unique(dev["subject"])
    print("dev subjects", subjects.tolist(), "windows", len(dev["y"]), flush=True)

    rows = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    done = {(int(r["heldout"]), int(r["k"]), int(r["draw"])) for r in rows}
    if done:
        print(f"[resume] {len(done)} rows already in {out_path}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for heldout in subjects:
        others = [int(s) for s in subjects if s != heldout]
        ho = dev["subject"] == heldout
        ho_streams = np.unique(dev["stream"][ho])
        for k in DRAWS:
            for draw, subset in enumerate(subsets(heldout, k, others)):
                if (int(heldout), k, draw) in done:
                    continue
                t0 = time.time()
                tr = np.isin(dev["subject"], subset)
                m_train = torch.as_tensor(logc[tr].astype(np.float64).mean(0), device=DEV)
                Xtr = featurize("ai", N0, logc, dev["cov"], dev["stream"], m_train,
                                np.unique(dev["stream"][tr]))[tr]
                Xho = featurize("ai", N0, logc, dev["cov"], dev["stream"], m_train,
                                ho_streams)[ho]
                pred = fit_predict(HEAD, 0, Xtr, dev["y"][tr], Xho)
                score = cell_mean(dev["y"][ho], pred, dev["stream"][ho], dev["context"][ho])
                row = dict(heldout=int(heldout), k=k, draw=draw,
                           subset=json.dumps(list(subset)), score=float(score),
                           seconds=round(time.time() - t0, 1))
                rows.append(row)
                print(row, flush=True)
                tmp = out_path.with_suffix(".tmp")
                pd.DataFrame(rows).to_csv(tmp, index=False)
                tmp.replace(out_path)  # atomic: a freeze cannot leave a partial CSV
    summarize(out_path)


if __name__ == "__main__":
    main()
