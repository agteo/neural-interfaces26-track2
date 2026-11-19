"""NB-127: d3h SWAPPED into the delay slot (score-only on NB-126 outputs).

NB-126 found d3h (product of early- and late-half delay3 heads) far stronger than d3 alone (LOSO +0.059,
8/8 up; known +0.014) but averaging it with d3 failed in the fusion (+0.0049 / -0.0025).  As NB-103 did for
delay over covbal, the stronger branch may need the whole slot.  Pre-declared before scoring (swap variant
not printed by NB-126):
  PRIMARY  urn(equalise(0.4 d3h + 0.1 ms + 0.5 nets)) vs NB-116;  GATE A or B.
  Also (not promotable): the swap without the urn vs NB-110.
CPU, < 1 GB, seconds.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402
from run_nb126_half_window_delay import OUT as O126, units_h  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-127"


def main():
    un = {u[1]: u for u in units()}; rows = []
    for scope, unit, y, st, ctx, run, br, d3, pa, pb in units_h(un):
        q = np.log(np.clip(pa, 1e-12, None)) + np.log(np.clip(pb, 1e-12, None)); q = np.exp(q - q.max(1, keepdims=True))
        d3h = q / q.sum(1, keepdims=True)
        sc = lambda p: cell_mean(y, p.argmax(1), st, ctx); urn = lambda p: apply(p, st, run, "sched", 1.0)
        eq = lambda c: equalise(0.4 * c + 0.1 * br["ms"] + 0.5 * br["nets"], st, 1.0, 30, False)
        for v, s in {"NB-116": sc(urn(eq(d3))), "NB-127 (primary)": sc(urn(eq(d3h))), "NB-110": sc(eq(d3)), "NB-110 swap d3h": sc(eq(d3h))}.items():
            rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 200); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.round(4).to_string())
        for a, b in (("NB-127 (primary)", "NB-116"), ("NB-110 swap d3h", "NB-110")):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:17s} vs {b:7s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)} down {int((dd < -1e-12).sum())}")
    print(); print(gate_line("GATE [NB-127 vs NB-116]", g["NB-127 (primary)"]["loso"], g["NB-127 (primary)"]["known"]))


if __name__ == "__main__":
    main()
