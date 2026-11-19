"""NB-128: quarter-window delay3 covariance (finer within-window time course than NB-126's halves).

NB-126: delay3 on each half of the window (two heads, product, "d3h") beat full-window d3 alone by +0.059
LOSO (8/8) and +0.014 known, but added nothing in the fusion (+0.0049 / -0.0025 averaged; NB-127 swap
+0.0073 / -0.0126).  NB-128 asks whether a finer time course (four 1 s segments, samples 0-119, 120-239,
240-359, 360-479) is stronger still, and whether that changes the fusion result.

Feature (build_nb101_feature_cache.py --feature delay3q): per band and segment the NB-104 order-3
embedding (lags 12, 5, 3, 2, 1, 1, 1; filtered over the full window), OAS 123 x 123 (from 96-118 samples,
so OAS shrinks hard); 28 matrices per window, band b segment s at 4 b + s.
Heads: NB-104 delay3 pipeline unchanged (matrix log -> causal per-session re-centering -> standardise ->
LogisticRegression C 1e-3, subject-balanced), one head per segment; d3q = normalised product of the four.

Pre-declared.  Reference NB-116 = urn(equalise(0.4 d3 + 0.1 ms + 0.5 nets)).
  PRIMARY  NB-128 = urn(equalise(0.4 (d3 + d3q) / 2 + 0.1 ms + 0.5 nets)) vs NB-116;  GATE A or B.
  Also (not promotable): swap urn(equalise(0.4 d3q + ...)) vs NB-116; d3q alone vs d3h alone and vs d3 alone;
  each segment alone.
CPU (4 threads, GPU hidden).  Build about 6 GB RAM (4.5 GB feature array), heads about 5 GB as NB-126;
36 fits, about 35 min.  Resumable (one npz per unit and segment in outputs/NB-128/), atomic.
"""
import os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean, featurize, log_cov_all  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb085_cell_diagnostic import meta, units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN, proba  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
FEAT, META = O / "NB-101/feat_delay3q.npy", O / "NB-101/feat_delay3q_meta.npz"
OUT = O / "NB-128"; D3 = O / "NB-104/delay3"; DH = O / "NB-126"
NSEG, C = 4, 1e-3
REF, PRIMARY = "NB-116", "NB-128 (primary)"


def load(splits, seg):
    z = np.load(META); keep = np.isin(z["split"], splits)
    d = {n: z[n][keep] for n in ("y", "subject", "stream", "context", "onset", "run")}; m = meta(splits)
    for n in ("y", "subject", "stream", "run"):
        assert np.array_equal(d[n], m[n]), f"delay3q {splits}: {n} order differs from the NB-085 meta"
    assert np.allclose(d["onset"], m["onset"])
    F = np.load(FEAT, mmap_mode="r"); assert F.shape[0] == len(keep) and F.shape[1] == 7 * NSEG
    F = np.ascontiguousarray(F[:, seg::NSEG][np.flatnonzero(keep)])     # 7 bands of one segment, needed rows only
    logc = np.empty_like(F)
    for b in range(F.shape[1]):
        logc[:, b:b + 1] = log_cov_all(F[:, b:b + 1])
    return d, F, logc


def run_unit(scope, name, splits, subj, seg, cache, un):
    path = OUT / f"seg{seg}" / f"{name}.npz"
    if path.exists():
        print("skip", name, seg, flush=True); return
    t0 = time.time()
    if (splits, seg) not in cache:
        cache.clear(); cache[(splits, seg)] = load(splits, seg)
    d, F, logc = cache[(splits, seg)]
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13))
    train = ~held; D = F.shape[-1]; P = D * (D + 1) // 2; nb = F.shape[1]
    X = np.empty((len(F), nb * P))
    for b in range(nb):
        lb = torch.as_tensor(logc[:, b:b + 1], dtype=torch.float64); cb = torch.as_tensor(F[:, b:b + 1], dtype=torch.float64)
        X[:, b * P:(b + 1) * P] = featurize(lb, cb, d["stream"], lb[train].mean(0), np.unique(d["stream"]), None)[0]
        del lb, cb
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X -= mu; X /= sd
    h = LogisticRegression(C=C, max_iter=500).fit(X[train], d["y"][train], sample_weight=group_weights(d["subject"][train]))
    p = proba(h, X[held]); yh = d["y"][held]; del X
    us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
    assert np.array_equal(np.concatenate([u[2] for u in us]), yh), f"{name}: order mismatch"
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, p=p, y=yh, stream=d["stream"][held]); os.replace(tmp, path)
    print(f"done {name} seg {seg}: {time.time() - t0:.0f}s", flush=True)


def product(ps):
    q = sum(np.log(np.clip(p, 1e-12, None)) for p in ps); q = np.exp(q - q.max(1, keepdims=True))
    return q / q.sum(1, keepdims=True)


def main():
    un = {u[1]: u for u in units()}; cache = {}
    for seg in range(NSEG):
        for scope, name, splits, subj in JOBS:
            run_unit(scope, name, splits, subj, seg, cache, un)
    cache.clear(); rows = []
    for scope, name, *_ in JOBS:
        zq = [np.load(OUT / f"seg{s}" / f"{name}.npz") for s in range(NSEG)]; zh = [np.load(DH / f"half{h}" / f"{name}.npz") for h in (0, 1)]
        z3 = np.load(D3 / f"{name}.npz"); us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        for u in us:
            sc_, unit, y, st, ctx, run, br = u[:7]; n = len(y); sl = slice(off, off + n); off += n
            d3 = z3["p"][sl]; segs = [z["p"][sl] for z in zq]; d3q = product(segs); d3h = product([z["p"][sl] for z in zh])
            sc = lambda p: cell_mean(y, p.argmax(1), st, ctx); urn = lambda p: apply(p, st, run, "sched", 1.0)
            eq = lambda c: equalise(0.4 * c + 0.1 * br["ms"] + 0.5 * br["nets"], st, 1.0, 30, False)
            V = {REF: sc(urn(eq(d3))), PRIMARY: sc(urn(eq((d3 + d3q) / 2))), "swap d3q": sc(urn(eq(d3q))),
                 "d3 alone": sc(d3), "d3h alone": sc(d3h), "d3q alone": sc(d3q), **{f"seg{s} alone": sc(p) for s, p in enumerate(segs)}}
            for v, s in V.items():
                rows.append(dict(scope=sc_, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 250); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.round(4).to_string())
        for a, b in ((PRIMARY, REF), ("swap d3q", REF), ("d3q alone", "d3h alone"), ("d3q alone", "d3 alone")):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:17s} vs {b:9s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)} down {int((dd < -1e-12).sum())}")
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[PRIMARY]["loso"], g[PRIMARY]["known"]))


if __name__ == "__main__":
    main()
