"""NB-142 stage 0: label-free class-mean tracking in a low-dimensional discriminant subspace (review idea B, 2026-11-20).

Basis: NB-141 / official Track 02 page - sealed sessions arrive in a non-chronological order, so every prefix of a
stream is a sample of the whole session.  NB-097b: true-label refits of both branches would give +0.075 LOSO; the
pseudo-label refits (NB-095/096) refit a ~50k-dim discriminative head on confident windows only and plateaued at
+0.01.  Here the adaptation is generative and low-dimensional: class means in a 20-dim subspace, updated with soft,
equal-prior responsibilities from ALL past windows.

Per unit (one within-stream shuffle, seed 0, applied BEFORE re-centering so everything is shuffle-consistent):
  X  = NB-104 delay3 features (matrix log -> causal per-session re-centering in shuffled order -> standardise).
  d3s = delay3 LR (C 1e-3, subject-balanced) on X: the shuffle-consistent delay3 baseline.
  Z  = PCA(20) of X fitted on training rows.  Shared-covariance Gaussian classifier (LDA, equal priors): source
       means mu_k and pooled within-class covariance (shrinkage 0.1) on training rows, subject-balanced; one scalar
       temperature fitted on training rows (NLL).
  Variants (all in shuffled order):
    lda_src     source means, no adaptation.
    oracle_half means re-estimated from the TRUE labels of the first half (prior n0 = 10 per class toward mu_k),
                scored on the second half only (ceiling; not deployable).  Paired with lda_src on the second half.
    em_causal   window t scored with means from windows < t; then means updated with its soft responsibilities
                (prior n0 = 10 per class).  Deployable.
    em_full     non-causal EM over the whole stream (10 iterations), same prior.  Bound for em_causal.
Fusion (shuffled order, d3s in the delay3 slot): REF = NB-110s = equalise(0.4 d3s + 0.1 ms + 0.5 nets);
  PRIMARY = equalise(0.4 (0.5 d3s + 0.5 em_causal) + 0.1 ms + 0.5 nets).  GATE A or B vs NB-110s.
Pre-declared kills: oracle_half - lda_src (second half) < +0.03 LOSO -> class-mean drift is not where the gain is;
  em_causal - lda_src < +0.015 on either scope -> label-free tracking does not recover it.
CPU (4 threads), about 3.5 GB RAM peak (float32 features), 10-20 min.  Resumable, one npz per unit, atomic.
"""
import os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.optimize import minimize_scalar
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

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-142"
C, K, N0, SHRINK, SEED = 1e-3, 20, 10.0, 0.1, 0
REF, PRIMARY = "NB-110s", "NB-142 (primary)"


class LDA:
    def __init__(self, Z, y, w):
        self.mu = np.stack([np.average(Z[y == k], 0, w[y == k]) for k in range(3)])
        R = Z - self.mu[y]; S = (R * w[:, None]).T @ R / w.sum()
        S = (1 - SHRINK) * S + SHRINK * np.trace(S) / len(S) * np.eye(len(S)); self.P = np.linalg.inv(S)
        L = self.logits(Z, self.mu)
        nll = lambda T: -np.mean(w * log_softmax(L / T)[np.arange(len(y)), y])
        self.T = minimize_scalar(nll, bounds=(0.05, 50), method="bounded").x

    def logits(self, Z, mu):
        D = Z[:, None, :] - mu[None]; return -0.5 * np.einsum("nkd,de,nke->nk", D, self.P, D)

    def proba(self, Z, mu):
        return np.exp(log_softmax(self.logits(Z, mu) / self.T))


def log_softmax(L):
    L = L - L.max(1, keepdims=True); return L - np.log(np.exp(L).sum(1, keepdims=True))


def em_causal(m, Z):
    S = N0 * m.mu.copy(); W = np.full(3, N0); out = np.empty((len(Z), 3))
    for t in range(len(Z)):
        p = m.proba(Z[t:t + 1], S / W[:, None])[0]; out[t] = p
        S += p[:, None] * Z[t]; W += p
    return out


def em_full(m, Z, iters=10):
    mu = m.mu.copy()
    for _ in range(iters):
        r = m.proba(Z, mu); mu = (N0 * m.mu + r.T @ Z) / (N0 + r.sum(0))[:, None]
    return m.proba(Z, mu)


def run_unit(name, splits, subj, cache):
    f = OUT / f"{name}.npz"
    if f.exists():
        print("skip", name, flush=True); return
    t0 = time.time()
    if splits not in cache:
        cache.clear(); cache[splits] = load(splits)
    d, F, logc = cache[splits]
    o = order(d["stream"], SEED); st = d["stream"][o]; y = d["y"][o]; sub = d["subject"][o]   # shuffled order
    held = sub == subj if subj is not None else np.isin(st, (4, 5, 12, 13)); train = ~held
    D = F.shape[-1]; P = D * (D + 1) // 2; nb = F.shape[1]; X = np.empty((len(F), nb * P), dtype=np.float32)
    for b in range(nb):
        lb = torch.as_tensor(logc[o, b:b + 1], dtype=torch.float64); cb = torch.as_tensor(F[o, b:b + 1], dtype=torch.float64)
        X[:, b * P:(b + 1) * P] = featurize(lb, cb, st, lb[train].mean(0), np.unique(st), None)[0]; del lb, cb
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X -= mu; X /= sd
    w = group_weights(sub[train])
    h = LogisticRegression(C=C, max_iter=500).fit(X[train], y[train], sample_weight=w)
    d3s = np.zeros((held.sum(), 3)); d3s[:, h.classes_.astype(int)] = h.predict_proba(X[held])
    pca = PCA(K, svd_solver="randomized", random_state=0).fit(X[train]); Z = pca.transform(X).astype(np.float64); del X
    Z /= Z[train].std(0); m = LDA(Z[train], y[train], w)
    res = dict(d3s=d3s, lda_src=m.proba(Z[held], m.mu), em_causal=np.empty_like(d3s), em_full=np.empty_like(d3s),
               oracle_half=np.full_like(d3s, np.nan), second=np.zeros(held.sum(), bool))
    hi = np.flatnonzero(held); sh = st[hi]
    for s in np.unique(sh):
        j = np.flatnonzero(sh == s); Zs = Z[hi[j]]; ys = y[hi[j]]
        res["em_causal"][j] = em_causal(m, Zs); res["em_full"][j] = em_full(m, Zs)
        a = len(j) // 2; first = Zs[:a]; yf = ys[:a]
        cnt = np.bincount(yf, minlength=3).astype(float); sums = np.stack([first[yf == k].sum(0) for k in range(3)])
        mu_o = (N0 * m.mu + sums) / (N0 + cnt)[:, None]
        res["oracle_half"][j[a:]] = m.proba(Zs[a:], mu_o); res["second"][j[a:]] = True
    OUT.mkdir(parents=True, exist_ok=True); tmp = OUT / f"{name}.tmp.npz"
    held_ch = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13))
    pos = np.searchsorted(np.flatnonzero(held_ch), o[held])          # shuffled held row -> chronological unit-concat row
    assert np.array_equal(d["y"][held_ch][pos], y[held])
    np.savez(tmp, y=y[held], stream=st[held], pos=pos, T=m.T, **res); os.replace(tmp, f)
    print(f"done {name}: T {m.T:.2f}, {time.time() - t0:.0f}s", flush=True)


def main():
    cache = {}
    for scope, name, splits, subj in JOBS:
        run_unit(name, splits, subj, cache)
    cache.clear(); un = {u[1]: u for u in units()}; rows = []
    for scope, name, *_ in JOBS:
        z = np.load(OUT / f"{name}.npz"); us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
        cat = lambda f: np.concatenate([f(u) for u in us])
        Y, ST, CTX = cat(lambda u: u[2]), cat(lambda u: u[3]), cat(lambda u: u[4])
        MS, NETS = cat(lambda u: u[6]["ms"]), cat(lambda u: u[6]["nets"]); pos = z["pos"]
        assert np.array_equal(Y[pos], z["y"]), f"{name}: shuffled order mismatch"
        for _, unit, y, st, ctx, run, br in us:
            j = np.flatnonzero(ST[pos] == st[0])                        # this unit's rows, in shuffled order
            ys, sts, ctxs, ms, nets = Y[pos][j], ST[pos][j], CTX[pos][j], MS[pos][j], NETS[pos][j]
            P = {k: z[k][j] for k in ("d3s", "lda_src", "em_causal", "em_full")}
            eq = lambda p: equalise(p, sts, 1.0, 30, False); sc = lambda p, msk=slice(None): cell_mean(ys[msk], p[msk].argmax(1), sts[msk], ctxs[msk])
            sec = z["second"][j]
            V = {REF: sc(eq(0.4 * P["d3s"] + 0.1 * ms + 0.5 * nets)),
                 PRIMARY: sc(eq(0.4 * (0.5 * P["d3s"] + 0.5 * P["em_causal"]) + 0.1 * ms + 0.5 * nets)),
                 "em_causal in d3 slot": sc(eq(0.4 * P["em_causal"] + 0.1 * ms + 0.5 * nets)),
                 "d3s alone": sc(P["d3s"]), "lda_src alone": sc(P["lda_src"]), "em_causal alone": sc(P["em_causal"]),
                 "em_full alone": sc(P["em_full"]),
                 "2nd half: lda_src": sc(P["lda_src"], sec), "2nd half: oracle_half": sc(z["oracle_half"][j], sec),
                 "2nd half: em_causal": sc(P["em_causal"], sec)}
            rows += [dict(scope=scope, unit=unit, variant=k, score=s) for k, s in V.items()]
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 220); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.round(4).T.to_string())
        for a, b in ((PRIMARY, REF), ("em_causal in d3 slot", REF), ("2nd half: oracle_half", "2nd half: lda_src"),
                     ("em_causal alone", "lda_src alone"), ("em_full alone", "lda_src alone"), ("lda_src alone", "d3s alone")):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum()); g.setdefault((a, b), {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:22s} vs {b:18s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[(PRIMARY, REF)]["loso"], g[(PRIMARY, REF)]["known"]))
    lo = g[("2nd half: oracle_half", "2nd half: lda_src")]["loso"][0]; e = g[("em_causal alone", "lda_src alone")]
    print(f"KILL oracle (< +0.03 LOSO): {'KILL' if lo < 0.03 else 'pass'} ({lo:+.4f});  "
          f"KILL em (< +0.015 either scope): {'KILL' if min(e['loso'][0], e['known'][0]) < 0.015 else 'pass'}")


if __name__ == "__main__":
    main()
