"""NB-085: where does hybrid H + causal AdaBN (the NB-084 configuration) lose balanced accuracy?

Analysis only: re-uses the saved NB-083 fold / known-session probabilities (plus the covbal, ms,
msa members from NB-065/072/079) and the covariance cache metadata.  No training, no GPU, small
memory.  For every scope (LOSO folds, P04/P10 later sessions) it reports, per stream x context
cell: balanced accuracy, per-class recall, predicted-vs-true class frequencies, the accuracy of
each branch (covbal, ms, nets) and an *oracle* additive log-probability bias bound (the best
balanced accuracy a per-cell constant bias could reach).  The oracle bound is not a method; it
only tells whether a label-free prior/bias correction (NB-086) can possibly help.
"""
import argparse, os, sys
from itertools import product
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-085"
COV_CACHE = O / "NB-036/oas_cov_run.npz"
HELD = {4: "P04 s2", 5: "P04 s3", 12: "P10 s2", 13: "P10 s3"}
FAMS = ("sh", "sha", "shB", "shBa", "fb", "fba")
N0 = 30
m3 = lambda z, k, suf="": np.mean([z[f"{k}{i}{suf}"] for i in range(3)], 0)
BIAS_GRID = np.arange(-2.0, 2.01, 0.1)


def meta(splits):
    """Window metadata in the exact order load_joined / load_all produce (cov cache only)."""
    z = np.load(COV_CACHE)
    d = {n: np.concatenate([z[f"{s}_{n}"] for s in splits]) for n in ("y", "subject", "record", "stream", "context", "onset", "run")}
    key = np.rec.fromarrays([d["subject"], d["record"], d["stream"], d["run"], np.round(d["onset"], 4)], names="subject,record,stream,run,onset")
    o = np.argsort(key, order=("subject", "record", "stream", "run", "onset")); d = {n: v[o] for n, v in d.items()}
    o = np.lexsort((d["onset"], d["run"], d["stream"])); return {n: v[o] for n, v in d.items()}


def H(cb, ms, msa, nets):
    return 0.4 * cb + 0.1 * (ms + msa) / 2 + 0.5 * np.mean([nets[f] for f in FAMS], 0)


def oracle_bias(logp, y):
    """Best balanced accuracy over constant log-prob biases (b0, b1, 0); the bound for any bias correction."""
    best = balanced_accuracy_score(y, logp.argmax(1)); arg = (0.0, 0.0)
    for b0, b1 in product(BIAS_GRID, BIAS_GRID):
        s = balanced_accuracy_score(y, (logp + np.array([b0, b1, 0.0])).argmax(1))
        if s > best + 1e-12:
            best, arg = s, (b0, b1)
    return best, arg


def units():
    """Yield (scope, unit, y, stream, context, run, branches) for every LOSO fold and the known sessions."""
    dev = meta(("train", "val"))
    for f in sorted((O / "NB-083").glob("probs_subject_*.npz")):
        h = int(f.stem.split("_")[-1]); z = np.load(f); m = dev["subject"] == h
        assert np.array_equal(z["y"], dev["y"][m]) and np.array_equal(z["stream"], dev["stream"][m]), f"fold {h}: metadata mismatch"
        w, b = (np.load(O / f"NB-{n}/probs_subject_{h}.npz") for n in ("065", "072"))
        nets = {fam: m3(z, fam, f"_adabn{N0}") for fam in FAMS}
        br = dict(covbal=w["covbal"], ms=(m3(w, "ms") + m3(b, "msa")) / 2, nets=np.mean([nets[f] for f in FAMS], 0))
        br["H"] = H(w["covbal"], m3(w, "ms"), m3(b, "msa"), nets)
        yield "loso", f"S{h}", z["y"], z["stream"], z["context"], dev["run"][m], br
    kp = O / "NB-083/probs_known.npz"
    if kp.exists():
        allm = meta(("train", "val", "test")); z = np.load(kp); g = np.load(O / "NB-079/global_probs.npz"); cv = np.load(O / "NB-079/cov_probs.npz")
        held = np.isin(allm["stream"], list(HELD))
        assert np.array_equal(z["y"], allm["y"][held]) and np.array_equal(z["stream"], allm["stream"][held]), "known: metadata mismatch"
        nets = {fam: m3(z, fam, f"_adabn{N0}") for fam in FAMS}
        br = dict(covbal=cv["covbal"], ms=(m3(g, "ms") + m3(g, "msa")) / 2, nets=np.mean([nets[f] for f in FAMS], 0))
        br["H"] = H(cv["covbal"], m3(g, "ms"), m3(g, "msa"), nets)
        for s in sorted(HELD):
            m = z["stream"] == s
            yield "known", HELD[s], z["y"][m], z["stream"][m], z["context"][m], allm["run"][held][m], {k: v[m] for k, v in br.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--no-oracle", action="store_true"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); cells, runs = [], []
    for scope, unit, y, st, ctx, run, br in units():
        for c in np.unique(ctx):
            m = ctx == c; yc = y[m]; p = br["H"][m]; pred = p.argmax(1)
            cm = confusion_matrix(yc, pred, labels=[0, 1, 2]); rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
            row = dict(scope=scope, unit=unit, context=int(c), n=int(m.sum()), bal_acc=balanced_accuracy_score(yc, pred),
                       rec0=rec[0], rec1=rec[1], rec2=rec[2],
                       true0=np.mean(yc == 0), true1=np.mean(yc == 1), true2=np.mean(yc == 2),
                       pred0=np.mean(pred == 0), pred1=np.mean(pred == 1), pred2=np.mean(pred == 2),
                       meanp0=p[:, 0].mean(), meanp1=p[:, 1].mean(), meanp2=p[:, 2].mean())
            for k in ("covbal", "ms", "nets"):
                row[f"bal_{k}"] = balanced_accuracy_score(yc, br[k][m].argmax(1))
            if not a.no_oracle:
                ob, (b0, b1) = oracle_bias(np.log(np.clip(p, 1e-9, 1)), yc)
                row.update(oracle_bias_bal=ob, oracle_gain=ob - row["bal_acc"], oracle_b0=b0, oracle_b1=b1)
            cells.append(row)
            for r in np.unique(run[m]):  # per run inside the cell: drift along the session
                mr = m & (run == r); pr = br["H"][mr].argmax(1)
                runs.append(dict(scope=scope, unit=unit, context=int(c), run=int(r), n=int(mr.sum()),
                                 acc=np.mean(pr == y[mr]), bal_acc=balanced_accuracy_score(y[mr], pr) if len(np.unique(y[mr])) == 3 else np.nan,
                                 pred0=np.mean(pr == 0), pred1=np.mean(pr == 1), pred2=np.mean(pr == 2)))
        print("done", scope, unit, flush=True)
    cells = pd.DataFrame(cells); runs = pd.DataFrame(runs)
    for df, name in ((cells, "cells_nb085.csv"), (runs, "runs_nb085.csv")):
        tmp = OUT / (name + ".tmp"); df.to_csv(tmp, index=False); os.replace(tmp, OUT / name)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\n== per cell (H_adabn30 = NB-084 configuration) =="); print(cells.round(3).to_string(index=False))
    for scope in ("loso", "known"):
        t = cells[cells.scope == scope]
        if t.empty: continue
        print(f"\n== {scope}: mean over cells by context ==")
        print(t.groupby("context")[["bal_acc", "rec0", "rec1", "rec2", "bal_covbal", "bal_ms", "bal_nets"] + (["oracle_bias_bal", "oracle_gain"] if "oracle_gain" in t else [])].mean().round(4).to_string())
        print(f"{scope}: cell-mean {t.bal_acc.mean():.4f}; mean per-class recall {t[['rec0', 'rec1', 'rec2']].mean().round(3).tolist()}; "
              f"mean predicted freq {t[['pred0', 'pred1', 'pred2']].mean().round(3).tolist()}")
        if "oracle_gain" in t:
            print(f"{scope}: oracle constant-bias bound {t.oracle_bias_bal.mean():.4f} (gain {t.oracle_gain.mean():+.4f}; cells with gain > 0.02: {(t.oracle_gain > 0.02).sum()}/{len(t)})")
    print("\n== per run (accuracy along the session) =="); print(runs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
