"""NB-117: causal cue-transition filter (follow-up pre-declared by NB-113).

NB-113 found weak cue-order structure beyond the urn: P(repeat) 0.280 vs 0.312 under within-run
permutation.  NB-117 is a first-order forward filter over the equalised NB-104 swap3 output:
    alpha_t(k) ∝ q_t(k) * sum_j alpha_{t-1}(j) M[j, k]       (alpha reset to uniform at each run start)
with q_t the equalised fused probabilities (uniform class prior, so q acts as a likelihood) and M the
3 x 3 transition matrix of consecutive cues within runs, counted on train + val labels of the TRAINING
subjects of each unit only (LOSO: the other subjects; known: all train + val runs, which exclude the
known later sessions), with +1 smoothing.  Runs at test time come from the nominal schedule
(36, 36, 30, 30, 30, 30), as the deployable urn; past window 192, no run restart.

Pre-declared.  Reference: NB-104 swap3 (NB-110).
  PRIMARY  transition filter on swap3; GATE A or B vs swap3.
  Also (sensitivity, for the spare-slot package): urn then transition filter, vs NB-112 urn; and the
  spare-slot bar LOSO >= 0, known >= +0.005 with >= 3/4 up for that combination.
CPU, seconds.  Writes outputs/NB-117/results_nb117.csv atomically.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb085_cell_diagnostic import meta  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb100_run_urn_prior import NOMINAL, apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402
from run_nb112_urn_on_delay3 import units_d3  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-117"
REF, PRIMARY = "NB-104 swap3", "transition (primary)"
STARTS = set(np.cumsum((0,) + NOMINAL[:-1]).tolist())


def transition_matrix(exclude_subject):
    d = meta(("train", "val")); M = np.ones((3, 3))
    for s in np.unique(d["stream"]):
        i = np.flatnonzero(d["stream"] == s)
        if exclude_subject is not None and d["subject"][i[0]] == exclude_subject: continue
        for r in np.unique(d["run"][i]):
            j = i[d["run"][i] == r]; y = d["y"][j[np.argsort(d["onset"][j])]].astype(int)
            np.add.at(M, (y[:-1], y[1:]), 1)
    return M / M.sum(1, keepdims=True)


def forward(q, stream, M):
    out = np.empty_like(q)
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s); a = None
        for t, i in enumerate(idx):
            prior = np.full(3, 1 / 3) if (t in STARTS or a is None) else a @ M
            a = q[i] * prior; a /= a.sum(); out[i] = a
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True); rows = []; Ms = {}
    for scope, unit, y, st, ctx, run, br, d3 in units_d3():
        key = int(unit[1:]) if scope == "loso" else None
        if key not in Ms:
            Ms[key] = transition_matrix(key)
        M = Ms[key]
        b = equalise(0.4 * d3 + 0.1 * br["ms"] + 0.5 * br["nets"], st, 1.0, 30, False); bu = apply(b, st, run, "sched", 1.0)
        sc = lambda q: cell_mean(y, q.argmax(1), st, ctx)
        for v, q in {REF: b, PRIMARY: forward(b, st, M), "NB-112 urn": bu, "urn + transition": forward(bu, st, M)}.items():
            rows.append(dict(scope=scope, unit=unit, variant=v, score=sc(q)))
    print("transition matrix (known unit, all train + val runs), rows = previous cue:\n", np.round(Ms[None], 3))
    print("P(repeat) per LOSO matrix: " + ", ".join(f"S{k} {np.trace(m) / 3:.3f}" for k, m in Ms.items() if k is not None))
    r = pd.DataFrame(rows); tmp = OUT / "results_nb117.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb117.csv")
    g, h = {}, {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        print(f"\n== {scope} =="); print(t.round(4).to_string())
        for a, b, store in ((PRIMARY, REF, g), ("urn + transition", "NB-112 urn", h), ("urn + transition", REF, None)):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum())
            print(f"  {a} vs {b} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)} down {int((dd < -1e-12).sum())}")
            if store is not None: store[scope] = (dd.mean(), up, len(dd))
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g["loso"], g["known"]))
    ok = h["loso"][0] >= 0 and h["known"][0] >= 0.005 and h["known"][1] >= 3
    print(f"SPARE-SLOT bar for adding it to NB-116 (urn + transition vs urn): LOSO {h['loso'][0]:+.4f}, known {h['known'][0]:+.4f}"
          f" up {h['known'][1]}/4 -> {'met' if ok else 'not met'}")


if __name__ == "__main__":
    main()
