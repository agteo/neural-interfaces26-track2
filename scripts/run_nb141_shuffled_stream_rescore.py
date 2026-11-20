"""NB-141 stage 0: re-score the decision layer on shuffled (non-chronological) session streams (2026-11-20).

Basis (Fable review 2026-11-20, verified on the official Track 02 page the same day): "Sealed order updated.
Windows no longer follow acquisition chronology."  The FAQ no longer says runs are ordered; sessions are still
separate streams with resets.  Every dev score since NB-086 replays chronological streams, and NB-116's urn
assumes run blocks (36, 36, 30 x 4) by window position.  NB-116 sealed +0.001 over NB-105 vs dev +0.005/+0.0135.

Stage 0 (score-only, saved member probabilities): within every stream, apply a fixed random permutation
(seeds 0, 1, 2), then run the decision layer in that order.  Caveat: members' own causal adaptation (delay3
re-centering, AdaBN, aligned inputs) stays as computed on chronological streams; stage 1 would recompute it.
Variants (raw = 0.4 d3 + 0.1 ms + 0.5 nets):
  raw;  NB-110 = equalise(raw, gamma 1, n0 30);  NB-116 = urn(NB-110, nominal schedule);
  equalise grid gamma {0.5, 1, 1.5} x n0 {10, 30, 60};  closed-loop (feedback) gamma 1 n0 30;
  urn on raw (no equalisation).
Read-outs: each variant minus shuffled NB-110 and minus shuffled NB-116 (mean over seeds, units up), plus the
chronological rows as a reproduction check of the recorded NB-116 numbers.
Kill (pre-declared): if no variant beats shuffled NB-110 by >= +0.015 on both scopes, the decision layer is not a
lever under shuffle; the useful output is still which package (NB-110 vs NB-116) is safer on shuffled streams.
CPU, under a few minutes, < 1 GB RAM.  Writes outputs/NB-141/results.csv atomically.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-141"; D3 = O / "NB-104/delay3"
SEEDS = (0, 1, 2)


def order(stream, seed):
    """Stream blocks kept in place; windows permuted within each stream (seed None = chronological)."""
    o = np.arange(len(stream))
    if seed is None:
        return o
    rng = np.random.default_rng(seed)
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s); o[idx] = rng.permutation(idx)
    return o


def variants(raw, st):
    z = np.zeros(len(st), dtype=int)                       # 'sched' mode uses window position only
    urn = lambda p: apply(p, st, z, "sched", 1.0)
    e110 = equalise(raw, st, 1.0, 30, False)
    V = {"raw": raw, "NB-110": e110, "NB-116": urn(e110), "urn on raw": urn(raw),
         "eq closed-loop g1 n30": equalise(raw, st, 1.0, 30, True)}
    for g in (0.5, 1.0, 1.5):
        for n0 in (10, 30, 60):
            V[f"eq g{g} n{n0}"] = equalise(raw, st, g, n0, False)
    return V


def main():
    OUT.mkdir(parents=True, exist_ok=True); un = {u[1]: u for u in units()}; rows = []
    for scope, name, *_ in JOBS:
        z3 = np.load(D3 / f"{name}.npz")["p"]; us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        for _, unit, y, st, ctx, run, br in us:
            n = len(y); sl = slice(off, off + n); off += n
            raw0 = 0.4 * z3[sl] + 0.1 * br["ms"] + 0.5 * br["nets"]
            for seed in (None,) + SEEDS:
                o = order(st, seed); V = variants(raw0[o], st[o])
                for k, p in V.items():
                    rows.append(dict(scope=scope, unit=unit, seed="chrono" if seed is None else seed, variant=k,
                                     score=cell_mean(y[o], p.argmax(1), st[o], ctx[o])))
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 220)
    for scope in ("loso", "known"):
        s = r[r.scope == scope]
        ch = s[s.seed == "chrono"].pivot(index="unit", columns="variant", values="score")
        sh = s[s.seed != "chrono"].groupby(["unit", "variant"]).score.mean().unstack()
        print(f"\n== {scope} ==  (chronological mean | shuffled mean over seeds; diffs on shuffled, units up)")
        lines = []
        for k in sh.columns:
            d110, d116 = sh[k] - sh["NB-110"], sh[k] - sh["NB-116"]
            lines.append((k, ch[k].mean(), sh[k].mean(), d110.mean(), int((d110 > 1e-12).sum()), d116.mean(), int((d116 > 1e-12).sum())))
        for k, c, m, a, ua, b, ub in sorted(lines, key=lambda x: -x[2]):
            print(f"  {k:24s} chrono {c:.4f} | shuffled {m:.4f} | vs NB-110 {a:+.4f} ({ua}/{len(sh)}) | vs NB-116 {b:+.4f} ({ub}/{len(sh)})")
        per_seed = s[s.seed != "chrono"].pivot_table(index="seed", columns="variant", values="score", aggfunc="mean")
        print("  per seed, NB-116 minus NB-110:", (per_seed["NB-116"] - per_seed["NB-110"]).round(4).to_dict())


if __name__ == "__main__":
    main()
