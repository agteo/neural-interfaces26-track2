"""NB-149: within-session neighbour propagation of the fused posterior (post-competition research, 2026-11-21).

Basis: NB-142 / NB-147 - class means move per session (true-label oracle +0.130), but class-mean tracking
collapses without labels.  This uses local structure instead: windows of the same session that are close in delay3
feature space may share a class even if the classes do not form three clean clusters.  The fused posterior is
smoothed over each window's nearest same-session neighbours.

Shared cache (also used by NB-150), per unit, seed-0 within-stream shuffle applied BEFORE re-centering (as NB-142):
  X = delay3 features re-centred in shuffled order, standardised; d3s = delay3 LR (C 1e-3, subject-balanced);
  Z = PCA(64) of X fitted on training rows, each dim scaled to unit training std, then rows L2-normalised (cosine);
  teacher q = NB-110s = equalise(0.4 d3s + 0.1 ms + 0.5 nets) in shuffled order (ms / nets as saved).
  -> outputs/NB-149/cache/<unit>.npz  (y, stream, pos, Z, d3s, teacher), atomic.

Stage 0 (labels used ONLY for the diagnostic): kNN purity = share of each window's k = 10 nearest same-session
  neighbours with its own class (chance ~ 0.33).  Pre-declared kill: LOSO purity < 0.45 -> local structure is too
  weak; propagation is still scored for the record but cannot be promoted.
Propagation (causal, label-free): window t, neighbours among windows < t of its session (k = min(10, t)):
  q'_t = (1 - a) q_t + a * mean_{j in kNN(t)} q_j,   a in {0.3 (PRIMARY), 0.5}.
  Bound (non-causal): neighbours from the whole session, 10 iterations of q <- (1 - a) q0 + a * W q.
GATE A or B vs NB-110s (gate_line).  CPU (4 threads), about 3.5 GB RAM peak, about 15 min.  Resumable, atomic.
"""
import os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean, featurize  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402
from run_nb104_multilag_delay import load  # noqa: E402
from run_nb141_shuffled_stream_rescore import order  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-149"; CACHE = OUT / "cache"
C, DIMS, SEED, K = 1e-3, 64, 0, 10
REF, PRIMARY = "NB-110s", "knn causal a0.3 (primary)"


def unit_ms_nets(un):
    out = {}
    for scope, name, *_ in JOBS:
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
        out[name] = tuple(np.concatenate([u[i] for u in us]) if i == 4 else np.concatenate([u[6][i] for u in us])
                          for i in ("ms", "nets", 4))
    return out


def build_cache(name, splits, subj, cache, MSN):
    f = CACHE / f"{name}.npz"
    if f.exists():
        print("skip cache", name, flush=True); return
    t0 = time.time()
    if splits not in cache:
        cache.clear(); cache[splits] = load(splits)
    d, F, logc = cache[splits]
    o = order(d["stream"], SEED); st = d["stream"][o]; y = d["y"][o]; sub = d["subject"][o]
    held = sub == subj if subj is not None else np.isin(st, (4, 5, 12, 13)); train = ~held
    held_ch = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13))
    pos = np.searchsorted(np.flatnonzero(held_ch), o[held]); assert np.array_equal(d["y"][held_ch][pos], y[held])
    D = F.shape[-1]; P = D * (D + 1) // 2; nb = F.shape[1]; X = np.empty((len(F), nb * P), dtype=np.float32)
    for b in range(nb):
        lb = torch.as_tensor(logc[o, b:b + 1], dtype=torch.float64); cb = torch.as_tensor(F[o, b:b + 1], dtype=torch.float64)
        X[:, b * P:(b + 1) * P] = featurize(lb, cb, st, lb[train].mean(0), np.unique(st), None)[0]; del lb, cb
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X -= mu; X /= sd; w = group_weights(sub[train])
    h = LogisticRegression(C=C, max_iter=500).fit(X[train], y[train], sample_weight=w)
    d3s = np.zeros((held.sum(), 3)); d3s[:, h.classes_.astype(int)] = h.predict_proba(X[held])
    pca = PCA(DIMS, svd_solver="randomized", random_state=0).fit(X[train]); Z = pca.transform(X).astype(np.float64); del X
    Z /= Z[train].std(0); Zh = Z[held]; Zh /= np.linalg.norm(Zh, axis=1, keepdims=True) + 1e-12
    ms, nets = MSN[0][pos], MSN[1][pos]; sth = st[held]
    teacher = equalise(0.4 * d3s + 0.1 * ms + 0.5 * nets, sth, 1.0, 30, False)
    CACHE.mkdir(parents=True, exist_ok=True); tmp = CACHE / f"{name}.tmp.npz"
    np.savez(tmp, y=y[held], stream=sth, pos=pos, Z=Zh, d3s=d3s, teacher=teacher); os.replace(tmp, f)
    print(f"cache {name}: {time.time() - t0:.0f}s", flush=True)


def knn_causal(Z, q, a, k=K):
    out = q.copy(); S = Z @ Z.T
    for t in range(1, len(Z)):
        kk = min(k, t); nb = np.argpartition(-S[t, :t], kk - 1)[:kk]
        out[t] = (1 - a) * q[t] + a * q[nb].mean(0)
    return out


def knn_full(Z, q, a, k=K, iters=10):
    S = Z @ Z.T; np.fill_diagonal(S, -np.inf); n = len(Z); W = np.zeros((n, n))
    nb = np.argpartition(-S, k - 1, axis=1)[:, :k]; W[np.repeat(np.arange(n), k), nb.ravel()] = 1.0 / k
    p = q.copy()
    for _ in range(iters):
        p = (1 - a) * q + a * W @ p
    return p


def purity(Z, y, k=K):
    S = Z @ Z.T; np.fill_diagonal(S, -np.inf); nb = np.argpartition(-S, k - 1, axis=1)[:, :k]
    return float(np.mean(y[nb] == y[:, None]))


def main():
    un = {u[1]: u for u in units()}; MSN = unit_ms_nets(un); cache = {}
    for scope, name, splits, subj in JOBS:
        build_cache(name, splits, subj, cache, MSN[name])
    cache.clear(); rows = []
    for scope, name, *_ in JOBS:
        z = np.load(CACHE / f"{name}.npz"); ctx_all = MSN[name][2][z["pos"]]
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
        for _, unit, *_r in us:
            j = np.flatnonzero(z["stream"] == _r[1][0]); y, st, ctx = z["y"][j], z["stream"][j], ctx_all[j]
            Z, q = z["Z"][j], z["teacher"][j]; sc = lambda p: cell_mean(y, p.argmax(1), st, ctx)
            chance = float(np.sum((np.bincount(y, minlength=3) / len(y)) ** 2))
            V = {REF: sc(q), PRIMARY: sc(knn_causal(Z, q, 0.3)), "knn causal a0.5": sc(knn_causal(Z, q, 0.5)),
                 "knn full a0.3 (bound)": sc(knn_full(Z, q, 0.3)), "knn full a0.5 (bound)": sc(knn_full(Z, q, 0.5)),
                 "diag: knn purity": purity(Z, y), "diag: purity chance": chance}
            rows += [dict(scope=scope, unit=unit, variant=k, score=s) for k, s in V.items()]
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} ==")
        print(t.mean().round(4).to_string())
        for a in [c for c in t.columns if c.startswith("knn")]:
            dd = t[a] - t[REF]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:26s} vs {REF} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
    pur = r[(r.scope == "loso") & (r.variant == "diag: knn purity")].score.mean()
    print(f"\nSTAGE 0 kNN purity (LOSO) {pur:.3f}: {'pass' if pur >= 0.45 else 'KILL (< 0.45; not promotable)'}")
    print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[PRIMARY]["loso"], g[PRIMARY]["known"]))


if __name__ == "__main__":
    main()
