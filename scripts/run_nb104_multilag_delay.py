"""NB-104: order-3 (multi-lag) delay-embedded covariance branch in place of covbal (NB-103 style swap).

NB-102 / NB-103: one lag per band (order-2 embedding [x(t); x(t + lag)], 82 x 82) beats covbal alone
(LOSO +0.029, known +0.055) and, swapped in for covbal, passes gate B (LOSO +0.0066, known +0.0225).
NB-104 samples the lag structure more densely: order-3 embedding [x(t); x(t + tau); x(t + 2 tau)] with
tau per band as NB-102 (12, 5, 3, 2, 1, 1, 1), OAS covariance 123 x 123 per band (shared builder,
--feature delay3).  This is the standard augmented-covariance form: it holds the lag-tau and lag-2tau
blocks and their cross term in one SPD matrix.

Branch: the covbal pipeline unchanged (matrix log -> causal per-session re-centering on the source
reference -> standardise -> LogisticRegression(C 1e-3, max_iter 500), subject-balanced weights), run
ONE BAND AT A TIME to bound memory (identical result: featurize is per band).  7 x 7626 = 53,382 dims.

Pre-declared:
  PRIMARY   swap3  equalise(0.4 delay3 + 0.1 ms + 0.5 nets)   (gamma 1, n0 30, raw)
  gate vs NB-087 (paired; pass if either):  A LOSO >= +0.02, >= 5/8 up, known >= -0.01;
                                             B LOSO >= -0.01, known >= +0.02, >= 3/4 up.
  SELECTION over NB-103 (to replace it as the package candidate): primary passes the gate AND its paired
  mean vs the NB-103 swap is >= +0.005 LOSO and >= 0 known.  Otherwise NB-103 stays the candidate.
  sensitivity (not promotable): branch alone vs NB-102 delay alone and covbal alone; error overlap vs
  NB-087; equalise(0.2 delay + 0.2 delay3 + 0.1 ms + 0.5 nets).
CPU (4 threads, GPU hidden).  Resumable, one npz per unit in outputs/NB-104/delay3/, atomic.
RAM about 5 GB peak (known unit): features 1.1 GB float32 + their logs 1.1 GB + tangent features 1.1 GB
+ one band in float64 (0.6 GB) + the head's training copy (0.8 GB).
"""
import argparse, os, sys, time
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
from run_nb101_phase_connectivity import gate_line  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
FEAT, META = O / "NB-101/feat_delay3.npy", O / "NB-101/feat_delay3_meta.npz"
OUT = O / "NB-104"
BR = OUT / "delay3"
DELAY = O / "NB-102/delay"
N0 = 30
REF, NB103, PRIMARY = "NB-087", "NB-103 swap", "swap3 (primary)"


def load(splits):
    z = np.load(META); keep = np.isin(z["split"], splits)
    d = {n: z[n][keep] for n in ("y", "subject", "stream", "context", "onset", "run")}; m = meta(splits)
    for n in ("y", "subject", "stream", "run"):
        assert np.array_equal(d[n], m[n]), f"delay3 {splits}: {n} order differs from the NB-085 meta"
    assert np.allclose(d["onset"], m["onset"])
    F = np.load(FEAT, mmap_mode="r"); assert F.shape[0] == len(keep)
    F = np.ascontiguousarray(F[np.flatnonzero(keep)])          # float32 copy of the needed rows only
    logc = np.empty_like(F)
    for b in range(F.shape[1]):
        logc[:, b:b + 1] = log_cov_all(F[:, b:b + 1])
    return d, F, logc


def run_unit(scope, name, splits, subj, cache, un, C=1e-3):
    path = BR / f"{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    t0 = time.time()
    if splits not in cache:
        cache.clear(); cache[splits] = load(splits)
        print(f"  loaded delay3 {splits}: {cache[splits][1].shape}, matrix logs {time.time() - t0:.0f}s", flush=True)
    d, F, logc = cache[splits]
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13))
    train = ~held; D = F.shape[-1]; P = D * (D + 1) // 2; nb = F.shape[1]
    X = np.empty((len(F), nb * P))
    for b in range(nb):                                         # featurize is per band: same result, bounded memory
        lb = torch.as_tensor(logc[:, b:b + 1], dtype=torch.float64); cb = torch.as_tensor(F[:, b:b + 1], dtype=torch.float64)
        X[:, b * P:(b + 1) * P] = featurize(lb, cb, d["stream"], lb[train].mean(0), np.unique(d["stream"]), None)[0]
        del lb, cb
    t1 = time.time()
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X -= mu; X /= sd
    h = LogisticRegression(C=C, max_iter=500).fit(X[train], d["y"][train], sample_weight=group_weights(d["subject"][train]))
    p = proba(h, X[held]); yh = d["y"][held]; del X
    us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
    assert np.array_equal(np.concatenate([u[2] for u in us]), yh), f"{name}: order mismatch with units()"
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, p=p, y=yh, stream=d["stream"][held], n_iter=h.n_iter_)
    os.replace(tmp, path)
    print(f"done delay3 {name}: features {t1 - t0:.0f}s, fit {time.time() - t1:.0f}s (n_iter {int(h.n_iter_.max())}), dim {len(mu)}", flush=True)


def paired(t, a, b):
    dd = t[a] - t[b]; return dd.mean(), int((dd > 1e-12).sum()), len(dd), dd.std(ddof=1) / np.sqrt(len(dd))


def score(un):
    rows = []
    for scope, name, *_ in JOBS:
        p = BR / f"{name}.npz"
        if not p.exists(): continue
        z, zd = np.load(p), np.load(DELAY / f"{name}.npz")
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        yy = np.concatenate([u[2] for u in us])
        assert np.array_equal(z["y"], yy) and np.array_equal(zd["y"], yy), f"{name}: order mismatch"
        for u in us:
            _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
            cb, ms, nets, d3, d2 = br["covbal"], br["ms"], br["nets"], z["p"][sl], zd["p"][sl]
            fuse = lambda q: equalise(q, st, 1.0, N0, False); sc = lambda q: cell_mean(y, q.argmax(1), st, ctx)
            ref = fuse(0.4 * cb + 0.1 * ms + 0.5 * nets); assert np.allclose(ref, fuse(br["H"]))
            rr, nr = ref.argmax(1) == y, d3.argmax(1) == y
            V = {REF: sc(ref), NB103: sc(fuse(0.4 * d2 + 0.1 * ms + 0.5 * nets)), PRIMARY: sc(fuse(0.4 * d3 + 0.1 * ms + 0.5 * nets)),
                 "swap 0.2 delay + 0.2 delay3": sc(fuse(0.2 * d2 + 0.2 * d3 + 0.1 * ms + 0.5 * nets)),
                 "delay3 alone": sc(d3), "delay alone (NB-102)": sc(d2), "covbal alone": sc(cb),
                 "right where NB-087 wrong": np.mean(nr & ~rr), "wrong where NB-087 right": np.mean(~nr & rr)}
            for v, s in V.items():
                rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows)
    if r.empty:
        print("nothing to score yet"); return
    tmp = OUT / "results_nb104.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb104.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); g, s = {}, {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if t.empty: continue
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string())
        for v in (NB103, PRIMARY, "swap 0.2 delay + 0.2 delay3"):
            m, up, n, se = paired(t, v, REF); g.setdefault(v, {})[scope] = (m, up, n)
            print(f"  {v:30s} vs NB-087 {m:+.4f} (SE {se:.4f}) up {up}/{n}")
        m, up, n, se = paired(t, PRIMARY, NB103); s[scope] = m
        print(f"  {PRIMARY:30s} vs NB-103 {m:+.4f} (SE {se:.4f}) up {up}/{n}")
        for a in ("delay alone (NB-102)", "covbal alone"):
            m, up, n, se = paired(t, "delay3 alone", a)
            print(f"  delay3 alone {t['delay3 alone'].mean():.4f} vs {a} {t[a].mean():.4f}: {m:+.4f} up {up}/{n}")
        print(f"  right-where-NB-087-wrong {t['right where NB-087 wrong'].mean():.3f}, wrong-where-NB-087-right {t['wrong where NB-087 right'].mean():.3f}")
    if len(s) < 2:
        print("\nincomplete: not all units scored yet"); return
    lines = {v: gate_line(f"{'GATE' if v == PRIMARY else 'reference' if v == NB103 else 'sensitivity'} [{v}]", g[v]["loso"], g[v]["known"])
             for v in (PRIMARY, NB103, "swap 0.2 delay + 0.2 delay3")}
    print(); [print(l) for l in lines.values()]
    passed, better = lines[PRIMARY].endswith("PASS"), s["loso"] >= 0.005 and s["known"] >= 0.0
    print(f"SELECTION vs NB-103: LOSO {s['loso']:+.4f} (>= +0.005), known {s['known']:+.4f} (>= 0) -> {'met' if better else 'not met'}")
    print(f"\nDECISION: {'NB-104 replaces NB-103 as the candidate -> user decision' if passed and better else 'NB-104 FAILS; NB-103 stays the candidate'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="one unit name, e.g. S0 (timing run) or known")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(); un = {u[1]: u for u in units()}
    if not a.score_only:
        BR.mkdir(parents=True, exist_ok=True); cache = {}
        for scope, name, splits, subj in JOBS:
            if a.only is None or a.only == name:
                run_unit(scope, name, splits, subj, cache, un)
    score(un)


if __name__ == "__main__":
    main()
