"""NB-115: temper the delay3 head's probabilities before fusion (Fable review 2026-11-17, rank 4).

The delay3 head is an LR on 53k dims with train accuracy 1.0; the nets are 18-model averages.  One
scalar T per evaluation unit: delay3 <- normalise(p ** (1 / T)), fitted by NLL on the OTHER units'
held-out delay3 probabilities (nested: each LOSO fold uses the other 7 folds; the known unit uses all
8 folds).  Fusion weights and equalisation unchanged.  Score-only from NB-104's saved outputs.

Pre-declared.  Reference: NB-104 swap3 (NB-110).
  STOP RULE  if every nested T lies in [0.8, 1.25], close without scoring.
  PRIMARY    equalise(0.4 tempered delay3 + 0.1 ms + 0.5 nets); GATE A or B vs swap3.
  Also printed (sensitivity): the same on top of the NB-112 urn, vs NB-112.
CPU, seconds.  Writes outputs/NB-115/results_nb115.csv atomically.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402
from run_nb112_urn_on_delay3 import units_d3  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-115"
REF, PRIMARY = "NB-104 swap3", "tempered (primary)"


def temper(p, T):
    q = np.clip(p, 1e-12, 1.0) ** (1.0 / T); return q / q.sum(1, keepdims=True)


def fit_T(P, Y):
    nll = lambda lt: -np.mean(np.log(temper(P, np.exp(lt))[np.arange(len(Y)), Y]))
    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.2), np.log(20)), method="bounded").x))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    U = list(units_d3()); loso = [u for u in U if u[0] == "loso"]
    Ts = {}
    for u in U:
        pool = [v for v in loso if v[1] != u[1]]
        Ts[u[1]] = fit_T(np.concatenate([v[7] for v in pool]), np.concatenate([v[2] for v in pool]).astype(int))
    print("nested T per unit: " + ", ".join(f"{k} {v:.2f}" for k, v in Ts.items()))
    if all(0.8 <= t <= 1.25 for t in Ts.values()):
        print("STOP RULE: every T in [0.8, 1.25] -> NB-115 CLOSED (delay3 is already calibrated across units)"); return
    rows = []
    for scope, unit, y, st, ctx, run, br, d3 in U:
        fuse = lambda c: equalise(0.4 * c + 0.1 * br["ms"] + 0.5 * br["nets"], st, 1.0, 30, False)
        sc = lambda q: cell_mean(y, q.argmax(1), st, ctx)
        b, bt = fuse(d3), fuse(temper(d3, Ts[unit]))
        V = {REF: sc(b), PRIMARY: sc(bt), "NB-112 urn": sc(apply(b, st, run, "sched", 1.0)),
             "tempered + urn": sc(apply(bt, st, run, "sched", 1.0)), "T": Ts[unit]}
        for v, s in V.items():
            rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows); tmp = OUT / "results_nb115.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb115.csv")
    g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        print(f"\n== {scope} =="); print(t.round(4).to_string())
        for a, b in ((PRIMARY, REF), ("tempered + urn", "NB-112 urn")):
            dd = t[a] - t[b]; print(f"  {a} vs {b} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {int((dd > 1e-12).sum())}/{len(dd)} down {int((dd < -1e-12).sum())}")
            if a == PRIMARY: g[scope] = (dd.mean(), int((dd > 1e-12).sum()), len(dd))
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g["loso"], g["known"]))


if __name__ == "__main__":
    main()
