"""NB-147: teacher-guided class-mean tracking on shuffled streams (review 2026-11-21, idea 1).

Basis: NB-142 - class means in a 20-dim delay3 LDA subspace move per session (true-label first-half means lift the
second half +0.130 LOSO), but label-free EM collapsed because the LDA's OWN responsibilities steered the update.
Here the responsibilities come from the fused NB-110 posterior (the teacher, 0.69 LOSO vs the LDA's 0.47), which
is already class-balanced by the causal prior equalisation; shuffled streams make every prefix a sample of the
whole session.

Per unit and shuffle seed (0, 1, 2; within-stream permutation BEFORE re-centering, as NB-142):
  X = delay3 features re-centred in shuffled order -> d3s = LR head (C 1e-3, subject-balanced);
  Z = PCA(20) of X (training rows) -> LDA (shared covariance, shrinkage 0.1, temperature on training rows), as NB-142.
  teacher q_t = equalise(0.4 d3s + 0.1 ms + 0.5 nets)_t   (NB-110s; ms / nets as saved, permuted)
  tracked:  window t scored with means from windows < t (prior n0 = 10 per class at the source means), then the
            means are updated with responsibilities q_t (the teacher's posterior for window t).  Causal.
  PRIMARY (pre-declared): NB-147 = equalise(0.4 (0.5 d3s + 0.5 tracked) + 0.1 ms + 0.5 nets); REF = NB-110s.
Bar (pre-declared, review): >= +0.02 on BOTH scopes, mean over the 3 seeds; otherwise drop.  Early stop: if seed 0
  is below +0.01 on both scopes, seeds 1 and 2 are skipped (the bar is out of reach).
CPU (4 threads), about 3.5 GB RAM peak, about 15 min per seed.  Resumable (npz per seed and unit), atomic.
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
from run_nb104_multilag_delay import load  # noqa: E402
from run_nb141_shuffled_stream_rescore import order  # noqa: E402
from run_nb142_class_mean_em import LDA, N0  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-147"
C, K, SEEDS = 1e-3, 20, (0, 1, 2)
REF, PRIMARY = "NB-110s", "NB-147 (primary)"


def tracked(m, Z, q):
    S = N0 * m.mu.copy(); W = np.full(3, N0); out = np.empty((len(Z), 3))
    for t in range(len(Z)):
        out[t] = m.proba(Z[t:t + 1], S / W[:, None])[0]
        S += q[t][:, None] * Z[t]; W += q[t]
    return out


def run_unit(name, splits, subj, cache, seed, MSN):
    f = OUT / f"seed{seed}" / f"{name}.npz"
    if f.exists():
        print("skip", seed, name, flush=True); return
    t0 = time.time()
    if splits not in cache:
        cache.clear(); cache[splits] = load(splits)
    d, F, logc = cache[splits]
    o = order(d["stream"], seed); st = d["stream"][o]; y = d["y"][o]; sub = d["subject"][o]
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
    pca = PCA(K, svd_solver="randomized", random_state=0).fit(X[train]); Z = pca.transform(X).astype(np.float64); del X
    Z /= Z[train].std(0); m = LDA(Z[train], y[train], w); Zh = Z[held]
    ms, nets = MSN[0][pos], MSN[1][pos]; sth = st[held]
    teacher = equalise(0.4 * d3s + 0.1 * ms + 0.5 * nets, sth, 1.0, 30, False)
    tr = np.empty_like(d3s)
    for s in np.unique(sth):
        j = np.flatnonzero(sth == s); tr[j] = tracked(m, Zh[j], teacher[j])
    f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_name(f"{name}.tmp.npz")
    np.savez(tmp, y=y[held], stream=sth, pos=pos, d3s=d3s, lda_src=m.proba(Zh, m.mu), tracked=tr, teacher=teacher); os.replace(tmp, f)
    print(f"done seed {seed} {name}: {time.time() - t0:.0f}s", flush=True)


def score(seed, un):
    rows = []
    for scope, name, *_ in JOBS:
        z = np.load(OUT / f"seed{seed}" / f"{name}.npz"); us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
        cat = lambda f: np.concatenate([f(u) for u in us]); pos = z["pos"]
        CTX, MS, NETS = cat(lambda u: u[4])[pos], cat(lambda u: u[6]["ms"])[pos], cat(lambda u: u[6]["nets"])[pos]
        for _, unit, *_r in us:
            j = np.flatnonzero(z["stream"] == _r[1][0]); y, st, ctx = z["y"][j], z["stream"][j], CTX[j]
            sc = lambda p: cell_mean(y, p.argmax(1), st, ctx)
            fu = lambda c: sc(equalise(0.4 * c + 0.1 * MS[j] + 0.5 * NETS[j], st, 1.0, 30, False))
            V = {REF: fu(z["d3s"][j]), PRIMARY: fu(0.5 * z["d3s"][j] + 0.5 * z["tracked"][j]),
                 "tracked in d3 slot": fu(z["tracked"][j]),
                 "d3s alone": sc(z["d3s"][j]), "lda_src alone": sc(z["lda_src"][j]), "tracked alone": sc(z["tracked"][j])}
            rows += [dict(seed=seed, scope=scope, unit=unit, variant=k, score=s) for k, s in V.items()]
    return pd.DataFrame(rows)


def summary(r, label):
    out = {}
    print(f"\n######## {label}")
    for scope in ("loso", "known"):
        t = r[r.scope == scope].groupby(["unit", "variant"]).score.mean().unstack(); print(f"== {scope} ==  means: " + ", ".join(f"{k} {v:.4f}" for k, v in t.mean().items()))
        for a, b in ((PRIMARY, REF), ("tracked in d3 slot", REF), ("tracked alone", "lda_src alone")):
            dd = t[a] - t[b]; out[(a, scope)] = dd.mean()
            print(f"  {a:20s} vs {b:14s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {int((dd > 1e-12).sum())}/{len(dd)}")
    return out


def main():
    un = {u[1]: u for u in units()}; cache = {}; frames = []
    msn = {}
    for scope, name, *_ in JOBS:
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
        msn[name] = (np.concatenate([u[6]["ms"] for u in us]), np.concatenate([u[6]["nets"] for u in us]))
    for seed in SEEDS:
        for scope, name, splits, subj in JOBS:
            run_unit(name, splits, subj, cache, seed, msn[name])
        frames.append(score(seed, un)); g = summary(frames[-1], f"seed {seed}")
        if seed == SEEDS[0] and max(g[(PRIMARY, "loso")], g[(PRIMARY, "known")]) < 0.01:
            print("EARLY STOP: seed 0 below +0.01 on both scopes; the +0.02 bar is out of reach."); break
    r = pd.concat(frames); OUT.mkdir(parents=True, exist_ok=True); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    g = summary(r, f"mean over seeds {sorted(r.seed.unique())}")
    ok = len(r.seed.unique()) == len(SEEDS) and min(g[(PRIMARY, "loso")], g[(PRIMARY, "known")]) >= 0.02
    print(f"\nBAR (+0.02 both scopes, 3 seeds): {'PASS' if ok else 'FAIL'} "
          f"(LOSO {g[(PRIMARY, 'loso')]:+.4f}, known {g[(PRIMARY, 'known')]:+.4f})")


if __name__ == "__main__":
    main()
