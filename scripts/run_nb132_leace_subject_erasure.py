"""NB-132: LEACE subject-identity erasure on the delay3 tangent features (research 2026-11-19, idea 1).

Basis: "The Identity Trap in EEG Foundation Models" (arXiv 2606.06647): EEG representations carry subject
identity at 13-89x a random null, and closed-form linear concept erasure (LEACE, Belrose et al. 2023) of the
subject axis raised task accuracy.  Our per-session re-centering removes each session's MEAN; LEACE removes
every linear direction that still predicts the subject (whitened cross-covariance with the subject one-hot).

Method (per unit; training rows only for every fitted quantity):
  X = NB-104 delay3 features (matrix log -> causal per-session re-centering -> standardise), 53,382 dims.
  V = top 1,000 right singular vectors of X[train] (torch.svd_lowrank, q 1000, niter 2, seed fixed).
  Z = X V; LEACE in Z with concept S = one-hot TRAINING SUBJECT: W = Sigma_zz^-1/2 (ridge 1e-6 x mean eigenvalue),
  P = projector onto colspan(W Sigma_zs); Z' = Z - W^+ P W (Z - mean_z);  X' = X - (Z - Z') V^T  (the change is
  confined to the 1,000-d subspace; everything else in X is untouched).  A fixed linear map per window: causal.
  Head: LogisticRegression C 1e-3, subject-balanced (as NB-104) on X'.
Variants: subj (PRIMARY, concept = subject); sess (concept = training stream, i.e. session; not promotable).

Pre-declared.  Reference NB-116 = urn(equalise(0.4 d3 + 0.1 ms + 0.5 nets)) with d3 = NB-104 delay3.
  PRIMARY  NB-132 = the same with d3 = erased-subject head;  GATE A or B vs NB-116.
  Also: d3 alone vs erased alone; the sess variant.
CPU (4 threads), about 6 GB RAM peak, 18 fits, about 45-60 min.  Resumable (npz per variant and unit), atomic.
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
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN, proba  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402
from run_nb104_multilag_delay import load  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-132"; D3 = O / "NB-104/delay3"
C, K = 1e-3, 1000
VARS = ("subj", "sess")
REF, PRIMARY = "NB-116", "NB-132 (primary)"


def leace_delta(Z, tr, concept):
    """Z - Z' for LEACE fitted on rows tr with a one-hot of `concept` (values on tr)."""
    Zt = Z[tr]; mz = Zt.mean(0); Zc = Zt - mz
    vals = np.unique(concept); S = (concept[:, None] == vals[None, :]).astype(np.float64); S -= S.mean(0)
    n = len(Zt); Szz = Zc.T @ Zc / n; Szs = Zc.T @ S / n
    e, U = np.linalg.eigh(Szz); e = np.clip(e, 0, None) + 1e-6 * e.mean()
    W = (U / np.sqrt(e)) @ U.T; Wp = (U * np.sqrt(e)) @ U.T
    M = W @ Szs; Uq, s, _ = np.linalg.svd(M, full_matrices=False); Q = Uq[:, s > 1e-10 * s.max()]
    A = Wp @ Q @ Q.T @ W                                                    # k x k
    return (Z - mz) @ A.T, Q.shape[1]


def run_unit(name, splits, subj, cache, un, scope):
    todo = [v for v in VARS if not (OUT / v / f"{name}.npz").exists()]
    if not todo:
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
    torch.manual_seed(13200)
    _, _, V = torch.svd_lowrank(torch.from_numpy(X[train]), q=K, niter=2); V = V.numpy()          # 53382 x K
    Z = X @ V; us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; yh = d["y"][held]
    assert np.array_equal(np.concatenate([u[2] for u in us]), yh), f"{name}: order mismatch"
    for v in todo:
        concept = (d["subject"] if v == "subj" else d["stream"])
        delta, r = leace_delta(Z, train, concept[train])                       # fitted on training rows only
        Xe = X - delta @ V.T
        h = LogisticRegression(C=C, max_iter=500).fit(Xe[train], d["y"][train], sample_weight=group_weights(d["subject"][train]))
        p = proba(h, Xe[held]); del Xe
        (OUT / v).mkdir(parents=True, exist_ok=True); tmp = OUT / v / f"{name}.tmp.npz"
        np.savez(tmp, p=p, y=yh, rank=r); os.replace(tmp, OUT / v / f"{name}.npz")
        print(f"done {name} {v} (erased rank {r}): {time.time() - t0:.0f}s", flush=True)
    del X, Z


def main():
    un = {u[1]: u for u in units()}; cache = {}
    for scope, name, splits, subj in JOBS:
        run_unit(name, splits, subj, cache, un, scope)
    cache.clear(); rows = []
    for scope, name, *_ in JOBS:
        z3 = np.load(D3 / f"{name}.npz")["p"]; zv = {v: np.load(OUT / v / f"{name}.npz")["p"] for v in VARS}
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        for u in us:
            _, unit, y, st, ctx, run, br = u; n = len(y); sl = slice(off, off + n); off += n
            sc = lambda p: cell_mean(y, p.argmax(1), st, ctx)
            fu = lambda c: apply(equalise(0.4 * c + 0.1 * br["ms"] + 0.5 * br["nets"], st, 1.0, 30, False), st, run, "sched", 1.0)
            V = {REF: sc(fu(z3[sl])), PRIMARY: sc(fu(zv["subj"][sl])), "sess erased": sc(fu(zv["sess"][sl])),
                 "d3 alone": sc(z3[sl]), "subj-erased alone": sc(zv["subj"][sl]), "sess-erased alone": sc(zv["sess"][sl])}
            for k, s in V.items():
                rows.append(dict(scope=scope, unit=unit, variant=k, score=s))
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 220); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.round(4).to_string())
        for a, b in ((PRIMARY, REF), ("sess erased", REF), ("subj-erased alone", "d3 alone"), ("sess-erased alone", "d3 alone")):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:18s} vs {b:8s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)} down {int((dd < -1e-12).sum())}")
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[PRIMARY]["loso"], g[PRIMARY]["known"]))


if __name__ == "__main__":
    main()
