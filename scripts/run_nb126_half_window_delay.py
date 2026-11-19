"""NB-126: half-window delay3 covariance, i.e. the time course of the order-3 delay covariance within the window.

Why: windows are trial-locked (about one per cue), but every covariance member pools the whole 4 s.
Event-related (de)synchronisation evolves within the trial, so the early half (0-2 s) and the late half
(2-4 s) carry different spatial-spectral structure, and pooling averages that away.  This is new
information for the covariance side, not a re-tuning of delay3: same bands, lags and order, same head,
only the time support changes.

Feature (build_nb101_feature_cache.py --feature delay3h): per band, the order-3 embedding of NB-104
computed separately on samples 0-239 and 240-479 (each filtered over the full window as before), OAS,
123 x 123; stored as 14 matrices per window, band b first half = 2b, second half = 2b + 1.
Heads: the NB-104 delay3 pipeline unchanged (matrix log -> causal per-session re-centering -> standardise
-> LogisticRegression C 1e-3, subject-balanced), one head per half (A = early, B = late), each 7 x 7626 dims.
d3h = normalised product pA * pB (the two halves as independent experts).

Pre-declared.  Reference NB-116 = urn(equalise(0.4 d3 + 0.1 ms + 0.5 nets)), the lead candidate.
  PRIMARY  NB-126 = urn(equalise(0.4 (d3 + d3h) / 2 + 0.1 ms + 0.5 nets));  GATE A or B vs NB-116.
  Also (not promotable): the same without the urn vs NB-110; d3h alone, pA alone, pB alone vs d3 alone;
  error overlap of d3h with d3.
CPU (4 threads, GPU hidden), about 5 GB RAM peak per head (as NB-124), about 20-30 min for 18 fits.
Resumable (one npz per unit and half in outputs/NB-126/), atomic.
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
FEAT, META = O / "NB-101/feat_delay3h.npy", O / "NB-101/feat_delay3h_meta.npz"
OUT = O / "NB-126"; D3 = O / "NB-104/delay3"
C = 1e-3
REF, PRIMARY = "NB-116", "NB-126 (primary)"


def load(splits, half):
    z = np.load(META); keep = np.isin(z["split"], splits)
    d = {n: z[n][keep] for n in ("y", "subject", "stream", "context", "onset", "run")}; m = meta(splits)
    for n in ("y", "subject", "stream", "run"):
        assert np.array_equal(d[n], m[n]), f"delay3h {splits}: {n} order differs from the NB-085 meta"
    assert np.allclose(d["onset"], m["onset"])
    F = np.load(FEAT, mmap_mode="r"); assert F.shape[0] == len(keep) and F.shape[1] == 14
    F = np.ascontiguousarray(F[:, half::2][np.flatnonzero(keep)])       # 7 bands of one half, needed rows only
    logc = np.empty_like(F)
    for b in range(F.shape[1]):
        logc[:, b:b + 1] = log_cov_all(F[:, b:b + 1])
    return d, F, logc


def run_unit(scope, name, splits, subj, half, cache, un):
    path = OUT / f"half{half}" / f"{name}.npz"
    if path.exists():
        print("skip", name, half, flush=True); return
    t0 = time.time()
    if (splits, half) not in cache:
        cache.clear(); cache[(splits, half)] = load(splits, half)
    d, F, logc = cache[(splits, half)]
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
    print(f"done {name} half {half}: {time.time() - t0:.0f}s", flush=True)


def units_h(un):
    for scope, name, *_ in JOBS:
        zs = [np.load(OUT / f"half{h}" / f"{name}.npz") for h in (0, 1)]; z3 = np.load(D3 / f"{name}.npz")
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        for u in us:
            n = len(u[2]); sl = slice(off, off + n); off += n
            yield u + (z3["p"][sl], zs[0]["p"][sl], zs[1]["p"][sl])


def main():
    un = {u[1]: u for u in units()}; cache = {}
    for half in (0, 1):
        for scope, name, splits, subj in JOBS:
            run_unit(scope, name, splits, subj, half, cache, un)
    cache.clear(); rows = []
    for scope, unit, y, st, ctx, run, br, d3, pa, pb in units_h(un):
        q = np.log(np.clip(pa, 1e-12, None)) + np.log(np.clip(pb, 1e-12, None)); q = np.exp(q - q.max(1, keepdims=True))
        d3h = q / q.sum(1, keepdims=True); mix = (d3 + d3h) / 2
        sc = lambda p: cell_mean(y, p.argmax(1), st, ctx); urn = lambda p: apply(p, st, run, "sched", 1.0)
        eq = lambda c: equalise(0.4 * c + 0.1 * br["ms"] + 0.5 * br["nets"], st, 1.0, 30, False)
        V = {REF: sc(urn(eq(d3))), PRIMARY: sc(urn(eq(mix))), "NB-110": sc(eq(d3)), "NB-110 + d3h": sc(eq(mix)),
             "d3 alone": sc(d3), "d3h alone": sc(d3h), "early half alone": sc(pa), "late half alone": sc(pb),
             "d3h right where d3 wrong": float(np.mean((d3h.argmax(1) == y) & (d3.argmax(1) != y)))}
        for v, s in V.items():
            rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 250); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.round(4).to_string())
        for a, b in ((PRIMARY, REF), ("NB-110 + d3h", "NB-110"), ("d3h alone", "d3 alone")):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:18s} vs {b:9s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)} down {int((dd < -1e-12).sum())}")
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[PRIMARY]["loso"], g[PRIMARY]["known"]))


if __name__ == "__main__":
    main()
