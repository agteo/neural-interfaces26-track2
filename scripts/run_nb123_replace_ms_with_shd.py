"""NB-123: replace the multiscale member (0.1) with NB-121's delay-embedded ShallowNet (score-only).

Why: the 2026-11-18 review's diagnosis: ms collapses to class 0 on P04's later sessions (balanced 0.38 / 0.39),
while NB-121's shD is a strong single net (LOSO alone near the 6-family nets).  NB-121 put shD inside the
nets average (1/7 of 0.5); NB-123 puts it in ms's 0.1 slot instead.

Pre-declared.  Reference NB-110 = equalise(0.4 delay3 + 0.1 ms + 0.5 nets).
  PRIMARY  equalise(0.4 delay3 + 0.1 shD + 0.5 nets); GATE A or B vs NB-110.
  Also: the same swap on the NB-116b stack vs NB-116b, spare-slot bar (LOSO >= 0; known >= +0.005, 3/4).
CPU, seconds; uses outputs/NB-121/probs_*.npz.  Writes outputs/NB-123/results.csv atomically.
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

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-123"; S121 = O / "NB-121"
T = 1.4863104998135215


def main():
    OUT.mkdir(parents=True, exist_ok=True); rows = []; cache = {}
    for scope, unit, y, st, ctx, run, br, d3 in units_d3():
        key = "known" if scope == "known" else f"subject_{unit[1:]}"
        if key not in cache: cache[key] = [np.load(S121 / f"probs_{key}.npz"), 0]
        z, off = cache[key]; sl = slice(off, off + len(y)); cache[key][1] += len(y)
        assert np.array_equal(z["y"][sl], y)
        shd = (z["shD0"][sl] + z["shD1"][sl]) / 2; ms, nets = br["ms"], br["nets"]
        sc = lambda q: cell_mean(y, q.argmax(1), st, ctx); eq = lambda H: equalise(H, st, 1.0, 30, False)
        urn = lambda q: apply(q, st, run, "sched", 1.0); d3t = temper(d3, T)
        V = {"NB-110": sc(eq(0.4 * d3 + 0.1 * ms + 0.5 * nets)), "NB-123 (primary)": sc(eq(0.4 * d3 + 0.1 * shd + 0.5 * nets)),
             "NB-116b": sc(urn(eq(0.4 * d3t + 0.1 * ms + 0.5 * nets))), "NB-116b, shD for ms": sc(urn(eq(0.4 * d3t + 0.1 * shd + 0.5 * nets))),
             "ms alone": sc(ms), "shD alone": sc(shd)}
        for v, s in V.items():
            rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 250); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.round(4).to_string())
        for a, b in (("NB-123 (primary)", "NB-110"), ("NB-116b, shD for ms", "NB-116b")):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:22s} vs {b:8s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)} down {int((dd < -1e-12).sum())}")
    print(); print(gate_line("GATE [NB-123 vs NB-110]", g["NB-123 (primary)"]["loso"], g["NB-123 (primary)"]["known"]))
    lo, kn = g["NB-116b, shD for ms"]["loso"], g["NB-116b, shD for ms"]["known"]
    print(f"spare-slot bar [NB-116b, shD for ms vs NB-116b]: LOSO {lo[0]:+.4f}, known {kn[0]:+.4f} up {kn[1]}/4 -> "
          f"{'met' if lo[0] >= 0 and kn[0] >= 0.005 and kn[1] >= 3 else 'not met'}")


if __name__ == "__main__":
    main()
