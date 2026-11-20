"""NB-150: balanced within-session clustering matched to the fused posterior (post-competition research, 2026-11-21).

Basis: NB-142 / NB-147 updated class means window by window and collapsed without labels.  Here each session's
windows are partitioned at once into three EQUAL-size clusters (cues are class-balanced by design), initialised and
named by the fused posterior, so no class can absorb the others.

Input: the NB-149 cache (outputs/NB-149/cache/<unit>.npz: shuffled-order delay3 PCA-64 cosine features Z, teacher
q = NB-110s).  Run run_nb149_session_knn_propagation.py first.
Balanced k-means (cosine, first 20 PCA dims re-normalised): centroids initialised as teacher-weighted means; each
  iteration assigns windows to clusters with capacity ceil(n / 3) by an optimal assignment (scipy
  linear_sum_assignment on the cost replicated per slot); 20 iterations.  Cluster c keeps the class of its
  initialisation; a Hungarian match of the cluster-mean teacher posterior to classes is reported as a check.
Combination: q'_t ∝ q_t * pi(t),  pi = 0.6 for the window's cluster class, 0.2 for the others (soft prior).
Variants:
  full (bound, non-causal): cluster the whole session.
  causal (PRIMARY): from window 30 on, re-cluster the windows <= t every 10 windows; window t takes the class of its
           nearest centroid of the latest clustering (computed on windows <= t); windows < 30 keep q_t.
Diagnostics (labels only for scoring): matched cluster accuracy (true labels, Hungarian) vs teacher accuracy.
Pre-declared kill: full (bound) below +0.01 over NB-110s on both scopes -> the balanced partition carries no usable
  class information.  GATE A or B for the causal variant vs NB-110s.  CPU, seconds to minutes, < 1 GB.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; CACHE = O / "NB-149/cache"; OUT = O / "NB-150"
DIMS, ITERS, START, EVERY, HI, LO = 20, 20, 30, 10, 0.6, 0.2
REF, PRIMARY = "NB-110s", "cluster causal (primary)"


def norm(Z):
    Z = Z[:, :DIMS]; return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)


def balanced_kmeans(Z, q):
    n = len(Z); cap = int(np.ceil(n / 3)); cent = (q.T @ Z) / q.sum(0)[:, None]
    lab = np.zeros(n, int)
    for _ in range(ITERS):
        cent /= np.linalg.norm(cent, axis=1, keepdims=True) + 1e-12
        cost = -(Z @ cent.T)                                   # n x 3, cosine distance up to a constant
        r, c = linear_sum_assignment(np.repeat(cost, cap, axis=1))
        new = np.empty(n, int); new[r] = c // cap
        if np.array_equal(new, lab) and _ > 0:
            break
        lab = new; cent = np.stack([Z[lab == k].mean(0) if (lab == k).any() else cent[k] for k in range(3)])
    return lab, cent / (np.linalg.norm(cent, axis=1, keepdims=True) + 1e-12)


def combine(q, lab):
    pi = np.full((len(q), 3), LO); pi[np.arange(len(q)), lab] = HI; p = q * pi; return p / p.sum(1, keepdims=True)


def causal(Z, q):
    lab = np.full(len(Z), -1); cent = None
    for t in range(len(Z)):
        if t + 1 >= START and ((t + 1 - START) % EVERY == 0 or cent is None):
            _, cent = balanced_kmeans(Z[:t + 1], q[:t + 1])
        if cent is not None:
            lab[t] = int(np.argmax(Z[t] @ cent.T))
    out = q.copy(); m = lab >= 0; out[m] = combine(q[m], lab[m]); return out


def matched_acc(lab, y):
    M = np.zeros((3, 3))
    for a, b in zip(lab, y):
        M[a, b] += 1
    r, c = linear_sum_assignment(-M); return M[r, c].sum() / len(y)


def main():
    if not CACHE.exists():
        sys.exit("NB-149 cache missing: run run_nb149_session_knn_propagation.py first")
    OUT.mkdir(parents=True, exist_ok=True); un = {u[1]: u for u in units()}; rows = []
    for scope, name, *_ in JOBS:
        z = np.load(CACHE / f"{name}.npz"); us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
        ctx_all = np.concatenate([u[4] for u in us])[z["pos"]]
        for _, unit, *_r in us:
            j = np.flatnonzero(z["stream"] == _r[1][0]); y, st, ctx = z["y"][j], z["stream"][j], ctx_all[j]
            Z, q = norm(z["Z"][j]), z["teacher"][j]; sc = lambda p: cell_mean(y, p.argmax(1), st, ctx)
            lab, _c = balanced_kmeans(Z, q)
            V = {REF: sc(q), "cluster full (bound)": sc(combine(q, lab)), PRIMARY: sc(causal(Z, q)),
                 "diag: cluster matched acc (true labels)": matched_acc(lab, y),
                 "diag: cluster-as-class acc (init naming)": float(np.mean(lab == y)),
                 "diag: teacher acc": float(np.mean(q.argmax(1) == y))}
            rows += [dict(scope=scope, unit=unit, variant=k, score=s) for k, s in V.items()]
            print(f"  {unit}: done", flush=True)
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} ==")
        print(t.mean().round(4).to_string())
        for a in ("cluster full (bound)", PRIMARY):
            dd = t[a] - t[REF]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:26s} vs {REF} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
    b = g["cluster full (bound)"]; kill = max(b["loso"][0], b["known"][0]) < 0.01
    print(f"\nKILL check (bound < +0.01 on both scopes): {'KILL' if kill else 'pass'}")
    print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[PRIMARY]["loso"], g[PRIMARY]["known"]))


if __name__ == "__main__":
    main()
