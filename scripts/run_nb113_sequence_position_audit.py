"""NB-113: cue-order structure and stream-position audit (Fable review 2026-11-17, rank 2).

1. Cue order within runs, labels of the train + val splits only (the public test split selects
   nothing): repeat probability P(y_t == y_{t-1}), longest same-class streak, and the fraction of
   run-aligned blocks of 3 (and 6) that are exactly balanced.  Each is compared with 2,000 random
   permutations of the same runs (same class counts), so the null already includes the urn.
2. Position: NB-104 swap3 (equalised) accuracy by window index within its stream
   (1-30, 31-60, 61-120, 121+), per scope.

Pre-declared stop rules:
  - sequence prior CLOSED if |P(repeat) - null| <= 0.05 and block balance is within the null's 95% range;
    otherwise the follow-up is a causal transition filter (LOSO-estimated), gated vs swap3.
  - cold start CLOSED if accuracy in windows 1-30 is within 0.05 of windows 31+ (both scopes).
CPU, < 1 GB, about 1-5 min.  Writes outputs/NB-113/*.csv atomically.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb085_cell_diagnostic import meta  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb112_urn_on_delay3 import units_d3  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-113"
BINS = ((0, 30), (30, 60), (60, 120), (120, 10 ** 6))


def run_stats(seqs):
    rep, streak, b3, b6 = [], [], [], []
    for s in seqs:
        rep.extend((s[1:] == s[:-1]).tolist())
        best = cur = 1
        for i in range(1, len(s)):
            cur = cur + 1 if s[i] == s[i - 1] else 1; best = max(best, cur)
        streak.append(best)
        for k, acc in ((3, b3), (6, b6)):
            for a in range(0, len(s) - k + 1, k):
                acc.append(np.array_equal(np.bincount(s[a:a + k], minlength=3), np.full(3, k // 3)))
    return np.mean(rep), np.mean(streak), np.mean(b3), np.mean(b6)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = meta(("train", "val")); seqs = []
    for s in np.unique(d["stream"]):
        i = np.flatnonzero(d["stream"] == s)
        for r in np.unique(d["run"][i]):
            j = i[d["run"][i] == r]; j = j[np.argsort(d["onset"][j])]; seqs.append(d["y"][j].astype(int))
    obs = run_stats(seqs); rng = np.random.default_rng(0)
    null = np.array([run_stats([rng.permutation(s) for s in seqs]) for _ in range(2000)])
    names = ("P(repeat)", "mean longest streak", "balanced blocks of 3", "balanced blocks of 6")
    tab = pd.DataFrame(dict(stat=names, observed=obs, null_mean=null.mean(0), null_lo=np.quantile(null, 0.025, 0),
                            null_hi=np.quantile(null, 0.975, 0)))
    tmp = OUT / "sequence.csv.tmp"; tab.to_csv(tmp, index=False); os.replace(tmp, OUT / "sequence.csv")
    print(f"runs {len(seqs)} (train + val), windows {sum(map(len, seqs))}")
    print(tab.round(4).to_string(index=False))
    seq_closed = abs(obs[0] - null[:, 0].mean()) <= 0.05 and all(tab.null_lo[k] <= obs[k] <= tab.null_hi[k] for k in (2, 3))
    print(f"SEQUENCE PRIOR: {'CLOSED (no structure beyond the urn)' if seq_closed else 'STRUCTURE FOUND -> transition-filter follow-up'}")

    rows = []
    for scope, unit, y, st, ctx, run, br, d3 in units_d3():
        q = equalise(0.4 * d3 + 0.1 * br["ms"] + 0.5 * br["nets"], st, 1.0, 30, False); ok = q.argmax(1) == y
        for s in np.unique(st):
            i = np.flatnonzero(st == s)
            for a, b in BINS:
                k = i[a:b]
                if len(k): rows.append(dict(scope=scope, unit=unit, stream=int(s), bin=f"{a + 1}-{min(b, len(i))}" if b < 10 ** 6 else f"{a + 1}+",
                                            lo=a, n=len(k), acc=float(ok[k].mean())))
    p = pd.DataFrame(rows); tmp = OUT / "position.csv.tmp"; p.to_csv(tmp, index=False); os.replace(tmp, OUT / "position.csv")
    cold = True
    for scope in ("loso", "known"):
        t = p[p.scope == scope]; w = t.groupby("lo").apply(lambda g: np.average(g.acc, weights=g.n), include_groups=False)
        first, rest = w.loc[0], np.average(t[t.lo > 0].acc, weights=t[t.lo > 0].n)
        print(f"\nposition ({scope}): accuracy by window index " + ", ".join(f"{lab}: {v:.3f}" for lab, v in zip(("1-30", "31-60", "61-120", "121+"), w.values)))
        print(f"  first 30 vs rest: {first:.3f} vs {rest:.3f} ({first - rest:+.3f})")
        print("  per unit (1-30 minus rest): " + ", ".join(
            f"{u} {np.average(g[g.lo == 0].acc, weights=g[g.lo == 0].n) - np.average(g[g.lo > 0].acc, weights=g[g.lo > 0].n):+.3f}"
            for u, g in t.groupby("unit")))
        cold &= rest - first <= 0.05
    print(f"COLD START: {'CLOSED (first-30 deficit <= 0.05)' if cold else 'DEFICIT > 0.05 -> worth a follow-up'}")


if __name__ == "__main__":
    main()
