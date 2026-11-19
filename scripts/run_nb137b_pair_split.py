"""NB-137b (score-only): pair-specific fusion for SUB vs WORD.

Basis: NB-137 audit - on unseen subjects delay3 separates SUB vs WORD at 0.619 (pairwise balanced accuracy) against
0.743 for the nets, while for the MI pairs d3 and nets are close (0.77 / 0.79); known units agree (0.765 vs 0.795).
NB-116 weights d3 0.4 on every pair.  Pre-declared PRIMARY (one variant): keep NB-116's raw fused P(MI); split the
remaining mass P(SUB)+P(WORD) by the nets' ratio nets[SUB] / (nets[SUB] + nets[WORD]); then equalise + urn as NB-116.
Sensitivity only (not promotable): split ratio from 0.5 nets + 0.5 fused (half-way).
GATE A or B vs NB-116.  Seconds, no fits.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402
O = ROOT / "tracks/bci_decoding/outputs"; D3 = O / "NB-104/delay3"; OUT = O / "NB-137"
REF, PRIMARY, HALF = "NB-116", "NB-137b (primary)", "half-way split"


def split(p, src):
    q = p.copy(); m = p[:, 1] + p[:, 2]; r = src[:, 1] / (src[:, 1] + src[:, 2] + 1e-12)
    q[:, 1] = m * r; q[:, 2] = m * (1 - r); return q


def main():
    OUT.mkdir(parents=True, exist_ok=True); un = {u[1]: u for u in units()}; rows = []
    for scope, name, *_ in JOBS:
        z3 = np.load(D3 / f"{name}.npz")["p"]; us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        for _, unit, y, st, ctx, run, br in us:
            n = len(y); sl = slice(off, off + n); off += n
            raw = 0.4 * z3[sl] + 0.1 * br["ms"] + 0.5 * br["nets"]
            fu = lambda p: cell_mean(y, apply(equalise(p, st, 1.0, 30, False), st, run, "sched", 1.0).argmax(1), st, ctx)
            V = {REF: fu(raw), PRIMARY: fu(split(raw, br["nets"])), HALF: fu(split(raw, 0.5 * br["nets"] + 0.5 * raw))}
            rows += [dict(scope=scope, unit=unit, variant=k, score=s) for k, s in V.items()]
    r = pd.DataFrame(rows); r.to_csv(OUT / "pair_split.csv", index=False); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.round(4).to_string())
        for a in (PRIMARY, HALF):
            dd = t[a] - t[REF]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:18s} vs {REF} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[PRIMARY]["loso"], g[PRIMARY]["known"]))


if __name__ == "__main__":
    main()
