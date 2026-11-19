"""NB-137 stage 0 (score-only): where does NB-116 lose?  Confusion structure per unit and per branch.

Basis: the MEG study of the same three tasks (Rakotonirina/Lotte et al., HBM 2023) finds word-vs-subtraction the
hardest pair (68% LOSO) and hands-vs-word the easiest (85%).  If NB-116's errors concentrate on one pair, a pair-
specific feature or expert is the next build; if they are spread, a pair expert cannot pay.
Reports: pooled confusion (rows true, normalised), per-unit pairwise balanced accuracy of each branch (d3, ms,
nets, NB-116) on each class pair (windows of the two classes only, argmax between the two), and the per-unit
recall of each class under NB-116.  Analysis only; no fits, < 0.5 GB.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
O = ROOT / "tracks/bci_decoding/outputs"; D3 = O / "NB-104/delay3"; OUT = O / "NB-137"
PAIRS = ((0, 1), (0, 2), (1, 2)); NAMES = ("MI", "SUB", "WORD")


def main():
    OUT.mkdir(parents=True, exist_ok=True); un = {u[1]: u for u in units()}; rows = []; conf = {"loso": np.zeros((3, 3)), "known": np.zeros((3, 3))}
    for scope, name, *_ in JOBS:
        z3 = np.load(D3 / f"{name}.npz")["p"]; us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        for _, unit, y, st, ctx, run, br in us:
            n = len(y); sl = slice(off, off + n); off += n; d3 = z3[sl]
            fused = apply(equalise(0.4 * d3 + 0.1 * br["ms"] + 0.5 * br["nets"], st, 1.0, 30, False), st, run, "sched", 1.0)
            pred = fused.argmax(1); c = np.zeros((3, 3))
            for t, p in zip(y, pred): c[t, p] += 1
            conf[scope] += c / c.sum(1, keepdims=True)
            row = dict(scope=scope, unit=unit, **{f"rec_{NAMES[k]}": c[k, k] / c[k].sum() for k in range(3)})
            for br_name, P in (("d3", d3), ("ms", br["ms"]), ("nets", br["nets"]), ("NB116", fused)):
                for a, b in PAIRS:
                    m = np.isin(y, (a, b)); q = P[m][:, [a, b]].argmax(1); yy = (y[m] == b).astype(int)
                    row[f"{br_name} {NAMES[a]}-{NAMES[b]}"] = np.mean([np.mean(q[yy == k] == k) for k in (0, 1)])
            rows.append(row)
    r = pd.DataFrame(rows); r.to_csv(OUT / "audit.csv", index=False); pd.set_option("display.width", 250)
    for scope in ("loso", "known"):
        k = r[r.scope == scope]; c = conf[scope] / len(k)
        print(f"\n== {scope}: mean confusion (rows true {NAMES}, cols pred) =="); print(np.round(c, 3))
        print(k[["unit"] + [f"rec_{n}" for n in NAMES]].round(3).to_string(index=False))
        cols = [col for col in r.columns if "-" in col]
        print("pairwise balanced accuracy (mean over units):"); print(k[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
