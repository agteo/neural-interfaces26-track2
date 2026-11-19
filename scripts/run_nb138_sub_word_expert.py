"""NB-138: a dedicated SUB-vs-WORD delay3 head (research 2026-11-19, option 2 follow-up).

Basis: NB-137 audit - SUB-WORD is NB-116's weakest pair on unseen subjects (0.764 vs 0.81-0.83 for the MI pairs),
and delay3 is weakest there (0.619) although it stays complementary (re-weighting toward the nets lost).  The
3-class LR trades the pair off against the MI boundaries; a binary head fitted on SUB and WORD windows only
spends all its capacity on that boundary.  MEG study of the same tasks: word-vs-subtraction is the hardest pair.

Method (per unit; training rows only): X = NB-104 delay3 features (matrix log -> causal per-session re-centering
-> standardise), as NB-132.  Binary LR C 1e-3, subject-balanced weights over the SUB/WORD training windows.
r = P(WORD | SUB or WORD) for every held window.
Pre-declared PRIMARY: d3' = d3 with its SUB+WORD mass re-split by r (P(MI) unchanged); NB-138 =
urn(equalise(0.4 d3' + 0.1 ms + 0.5 nets)).  GATE A or B vs NB-116.  Also d3' alone vs d3 alone.
CPU (4 threads), about 5 GB RAM peak, 9 fits, about 20-30 min.  Resumable (npz per unit), atomic.
"""
import os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean, featurize  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402
from run_nb104_multilag_delay import load  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-138"; D3 = O / "NB-104/delay3"
C = 1e-3
REF, PRIMARY = "NB-116", "NB-138 (primary)"


def run_unit(name, splits, subj, cache):
    f = OUT / f"{name}.npz"
    if f.exists():
        print("skip", name, flush=True); return
    t0 = time.time()
    if splits not in cache:
        cache.clear(); cache[splits] = load(splits)
    d, F, logc = cache[splits]
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13)); train = ~held
    D = F.shape[-1]; P = D * (D + 1) // 2; nb = F.shape[1]
    X = np.empty((len(F), nb * P))
    for b in range(nb):
        lb = torch.as_tensor(logc[:, b:b + 1], dtype=torch.float64); cb = torch.as_tensor(F[:, b:b + 1], dtype=torch.float64)
        X[:, b * P:(b + 1) * P] = featurize(lb, cb, d["stream"], lb[train].mean(0), np.unique(d["stream"]), None)[0]; del lb, cb
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X -= mu; X /= sd
    pair = train & np.isin(d["y"], (1, 2))
    h = LogisticRegression(C=C, max_iter=500).fit(X[pair], (d["y"][pair] == 2).astype(int), sample_weight=group_weights(d["subject"][pair]))
    r = h.predict_proba(X[held])[:, 1]; del X
    OUT.mkdir(parents=True, exist_ok=True); tmp = OUT / f"{name}.tmp.npz"
    np.savez(tmp, r=r, y=d["y"][held]); os.replace(tmp, f); print(f"done {name}: {time.time() - t0:.0f}s", flush=True)


def resplit(p, r):
    q = p.copy(); m = p[:, 1] + p[:, 2]; q[:, 1] = m * (1 - r); q[:, 2] = m * r; return q


def main():
    cache = {}
    for scope, name, splits, subj in JOBS:
        run_unit(name, splits, subj, cache)
    cache.clear(); un = {u[1]: u for u in units()}; rows = []
    for scope, name, *_ in JOBS:
        z3 = np.load(D3 / f"{name}.npz")["p"]; zr = np.load(OUT / f"{name}.npz")
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        assert np.array_equal(np.concatenate([u[2] for u in us]), zr["y"]), f"{name}: order mismatch"
        for _, unit, y, st, ctx, run, br in us:
            n = len(y); sl = slice(off, off + n); off += n; d3 = z3[sl]; d3e = resplit(d3, zr["r"][sl])
            sc = lambda p: cell_mean(y, p.argmax(1), st, ctx)
            fu = lambda c: apply(equalise(0.4 * c + 0.1 * br["ms"] + 0.5 * br["nets"], st, 1.0, 30, False), st, run, "sched", 1.0)
            m = np.isin(y, (1, 2)); pb = lambda p: np.mean([np.mean((p[m][:, 2] > p[m][:, 1])[y[m] == k] == (k == 2)) for k in (1, 2)])
            V = {REF: sc(fu(d3)), PRIMARY: sc(fu(d3e)), "d3 alone": sc(d3), "d3' alone": sc(d3e),
                 "pair: d3": pb(d3), "pair: binary expert": pb(d3e)}
            rows += [dict(scope=scope, unit=unit, variant=k, score=s) for k, s in V.items()]
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 220); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.round(4).to_string())
        for a, b in ((PRIMARY, REF), ("d3' alone", "d3 alone"), ("pair: binary expert", "pair: d3")):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:20s} vs {b:9s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[PRIMARY]["loso"], g[PRIMARY]["known"]))


if __name__ == "__main__":
    main()
