"""NB-118 and NB-119: two pre-declared decision-layer changes on the NB-104 fusion (score-only).

NB-118: closed-loop prior equalisation with gamma 1.5 (feedback on the adjusted output).  NB-086 ran an
        18-variant grid on NB-084; every variant was positive and closed-loop gamma 1.5 was best on known
        (+0.043) but was not the pre-declared choice.  Re-tested here as the single pre-declared variant on
        the current base.
NB-119: fusion weight 0.5 on delay3 (0.5 delay3 + 0.1 ms + 0.4 nets).  The 0.4 weight was frozen for
        covbal (NB-097a: 0.5 covbal hurt, -0.007); delay3 alone is stronger than covbal (LOSO 0.58 vs 0.55).

Pre-declared.  Reference: NB-104 swap3 (NB-110); each primary gated A or B vs swap3.
Also printed (not a gate): each change on top of the NB-116b stack (temper T 1.486 + urn) vs NB-116b,
and the spare-slot bar there (LOSO >= 0; known >= +0.005 with >= 3/4 up).
CPU, seconds.  Writes outputs/NB-118/results.csv atomically.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402
from run_nb112_urn_on_delay3 import units_d3  # noqa: E402
from run_nb115_delay_temperature import temper  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-118"
T = 1.4863104998135215  # NB-116b
REF, B116 = "NB-110 (swap3)", "NB-116b"


def main():
    OUT.mkdir(parents=True, exist_ok=True); rows = []
    for scope, unit, y, st, ctx, run, br, d3 in units_d3():
        ms, nets = br["ms"], br["nets"]; sc = lambda q: cell_mean(y, q.argmax(1), st, ctx)
        H = lambda c, w=0.4: w * c + 0.1 * ms + (0.9 - w) * nets
        urn = lambda q: apply(q, st, run, "sched", 1.0)
        V = {REF: equalise(H(d3), st, 1.0, 30, False),
             "NB-118 closed-loop g1.5": equalise(H(d3), st, 1.5, 30, True),
             "NB-119 delay3 w0.5": equalise(H(d3, 0.5), st, 1.0, 30, False),
             B116: urn(equalise(H(temper(d3, T)), st, 1.0, 30, False)),
             "NB-116b + NB-118": urn(equalise(H(temper(d3, T)), st, 1.5, 30, True)),
             "NB-116b + NB-119": urn(equalise(H(temper(d3, T), 0.5), st, 1.0, 30, False))}
        for v, q in V.items():
            rows.append(dict(scope=scope, unit=unit, variant=v, score=sc(q)))
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 250); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        print(f"\n== {scope} =="); print(t.round(4).to_string())
        for a, b in (("NB-118 closed-loop g1.5", REF), ("NB-119 delay3 w0.5", REF), ("NB-116b + NB-118", B116), ("NB-116b + NB-119", B116)):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:26s} vs {b:15s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)} down {int((dd < -1e-12).sum())}")
    print()
    for a in ("NB-118 closed-loop g1.5", "NB-119 delay3 w0.5"):
        print(gate_line(f"GATE [{a} vs {REF}]", g[a]["loso"], g[a]["known"]))
    for a in ("NB-116b + NB-118", "NB-116b + NB-119"):
        lo, kn = g[a]["loso"], g[a]["known"]; ok = lo[0] >= 0 and kn[0] >= 0.005 and kn[1] >= 3
        print(f"spare-slot bar [{a} vs {B116}]: LOSO {lo[0]:+.4f}, known {kn[0]:+.4f} up {kn[1]}/4 -> {'met' if ok else 'not met'}")


if __name__ == "__main__":
    main()
