"""NB-112: NB-100's per-run urn prior (nominal schedule, unchanged) on the NB-104 swap3 fusion.

NB-100 on NB-087: LOSO +0.003 (5/8), known +0.011 (3/4); gate failed but positive on both scopes.
Never evaluated on the delay3 fusion.  Score-only from saved outputs (Fable review 2026-11-17, rank 1).

Pre-declared.  Reference: NB-104 swap3 = equalise(0.4 delay3 + 0.1 ms + 0.5 nets) (the NB-110 package).
  PRIMARY  NB-100's primary unchanged: exact urn forward filter, own posterior, nominal schedule
           (36, 36, 30, 30, 30, 30), tau 1, applied to the equalised swap3 output.
  GATE     A or B vs swap3 (gate_line).
  SPARE-SLOT bar (weaker than the gate; using it is the user's decision): LOSO >= 0, known >= +0.005
           with >= 3/4 up.
  Sensitivity (not promotable): true-run ceiling (b_true), shift -3 schedule.
CPU, < 1 GB, about 2 min.  Writes outputs/NB-112/results_nb112.csv atomically.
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
from run_nb100_run_urn_prior import apply, shifted, smoke_tests  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
OUT, D3 = O / "NB-112", O / "NB-104/delay3"
REF, PRIMARY = "NB-104 swap3", "urn_nom_t1 (primary)"


def units_d3():
    """units() with the matching slice of NB-104's delay3 probabilities."""
    un = {u[1]: u for u in units()}
    for scope, name, *_ in JOBS:
        z = np.load(D3 / f"{name}.npz"); us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        assert np.array_equal(z["y"], np.concatenate([u[2] for u in us])), f"{name}: order mismatch"
        for u in us:
            n = len(u[2]); yield u + (z["p"][off:off + n],); off += n


def main():
    OUT.mkdir(parents=True, exist_ok=True); rows = []; tested = False
    for scope, unit, y, st, ctx, run, br, d3 in units_d3():
        base = equalise(0.4 * d3 + 0.1 * br["ms"] + 0.5 * br["nets"], st, 1.0, 30, False)
        if not tested:
            smoke_tests(base); tested = True
        V = {REF: base, PRIMARY: apply(base, st, run, "sched", 1.0),
             "urn_shift-3_t1": apply(base, st, run, "sched", 1.0, schedule=shifted(3)),
             "urn_true_runs_t1 (ceiling-ish)": apply(base, st, run, "true", 1.0)}
        for v, q in V.items():
            rows.append(dict(scope=scope, unit=unit, variant=v, score=cell_mean(y, q.argmax(1), st, ctx)))
    r = pd.DataFrame(rows); tmp = OUT / "results_nb112.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb112.csv")
    pd.set_option("display.width", 250); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string())
        for v in t.columns:
            if v == REF: continue
            dd = t[v] - t[REF]; up = int((dd > 1e-12).sum())
            print(f"  {v:32s} vs {REF} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)} down {int((dd < -1e-12).sum())}")
            if v == PRIMARY: g[scope] = (dd.mean(), up, len(dd))
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g["loso"], g["known"]))
    spare = g["loso"][0] >= 0 and g["known"][0] >= 0.005 and g["known"][1] >= 3
    print(f"SPARE-SLOT bar (LOSO >= 0; known >= +0.005, >= 3/4 up): LOSO {g['loso'][0]:+.4f}, known {g['known'][0]:+.4f}"
          f" up {g['known'][1]}/4 -> {'met (user decision)' if spare else 'not met'}")


if __name__ == "__main__":
    main()
