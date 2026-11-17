"""NB-109: causal per-session re-stretch of the order-3 delay branch (NB-104), as a member of the fusion.

Why (Fable review 2026-11-16): the delay branch only re-centres each session (causal reference), then
standardises with FIXED training mean / SD.  The nets also adapt scale per session (causal AdaBN, worth
+0.035 to +0.045 on known, NB-081/083) and NB-080 traced P04's drift to feature scale.  direction.md has
listed a "stretch step" several times; no config ran it.

Stretch (per stream, per band, ONE scalar; current and earlier windows only):
    q_t   = ||f_t||^2                      squared norm of the band's tangent features (after re-centring)
    s_t   = (N0 * v0 + sum_{i<=t} q_i) / (N0 + t)        v0 = mean q over the TRAINING rows, N0 = 30
    f_t  <- f_t * sqrt(v0 / s_t)
applied identically to training and held-out streams, before the standardiser.  7 scalars per session
(not per-feature variances: NB-088 punished over-adaptation).  Everything else is NB-104's branch
(order-3 OAS 123 x 123 per band, matrix log, causal re-centring, LR C 1e-3, subject-balanced weights).

Pre-declared (reference NB-103, submitted, sealed 0.752):
  PRIMARY   equalise(0.4 stretch3 + 0.1 ms + 0.5 nets)   gamma 1, n0 30
  STOP RULE (run --only known first): stretch3 alone vs delay3 alone (NB-104 outputs) on the 4 known
            units must gain >= +0.01 with >= 3/4 up; otherwise NB-109 FAILS, closed, no variants.
  GATE      primary vs NB-103, paired: A or B (gate_line).
  FOLD-IN   primary vs NB-104 swap3 (0.4 delay3 + ...) must be >= 0 on LOSO AND known, so the stretch
            adds on top of the order-3 package candidate.
  CONFIRM   a pass needs the same rules at C 3e-4 (--C 3e-4) before it enters the NB-104 package.
CPU (4 threads).  RAM about 5 GB peak on the known unit (as NB-104).  About 15-25 min for all units.
Resumable: one npz per unit in outputs/NB-109/<arm>/, written atomically.
"""
import argparse, os, sys, time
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
from run_nb101_phase_connectivity import gate_line  # noqa: E402
from run_nb104_multilag_delay import load, paired  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-109"
D3, D2 = O / "NB-104/delay3", O / "NB-102/delay"
N0 = 30           # fusion equalisation (frozen)
STRETCH_N0 = 30   # pseudo-windows of the training scale
REF, SWAP3, PRIMARY = "NB-103", "NB-104 swap3", "stretch3 (primary)"


def stretch(Xb, stream, v0):
    """In place: causal per-stream scale correction of one band's features (rows in acquisition order).
    Returns the factor per row."""
    fac = np.empty(len(Xb))
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s)
        q = np.einsum("ij,ij->i", Xb[idx], Xb[idx])
        st = (STRETCH_N0 * v0 + np.cumsum(q)) / (STRETCH_N0 + np.arange(1, len(idx) + 1))
        fac[idx] = np.sqrt(v0 / st)
    Xb *= fac[:, None]
    return fac


def stretch_check(rng=np.random.default_rng(0)):
    """Explicit loop == vectorised; a later window never changes an earlier one."""
    X = rng.normal(size=(40, 6)) * np.r_[np.ones(20), 3 * np.ones(20)][:, None]; st = np.r_[np.zeros(15), np.ones(25)]
    a = X.copy(); stretch(a, st, 1.7)
    b = X.copy()
    for s in (0, 1):
        idx = np.flatnonzero(st == s); tot = 0.0
        for t, i in enumerate(idx, 1):
            tot += X[i] @ X[i]; b[i] = X[i] * np.sqrt(1.7 / ((STRETCH_N0 * 1.7 + tot) / (STRETCH_N0 + t)))
    assert np.allclose(a, b), "stretch: vectorised != loop"
    c = X.copy(); c[30] *= 5; c[14] *= 5; stretch(c, st, 1.7)
    assert np.allclose(a[:14], c[:14]) and np.allclose(a[15:30], c[15:30]), "stretch: future window changed earlier features"


def run_unit(scope, name, splits, subj, cache, un, C, arm):
    path = OUT / arm / f"{name}.npz"
    if path.exists():
        print("skip", arm, name, flush=True); return
    t0 = time.time()
    if splits not in cache:
        cache.clear(); cache[splits] = load(splits)
        print(f"  loaded delay3 {splits}: {cache[splits][1].shape}, matrix logs {time.time() - t0:.0f}s", flush=True)
    d, F, logc = cache[splits]
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13))
    train = ~held; D = F.shape[-1]; P = D * (D + 1) // 2; nb = F.shape[1]
    X = np.empty((len(F), nb * P)); fac = np.empty((len(F), nb))
    for b in range(nb):
        lb = torch.as_tensor(logc[:, b:b + 1], dtype=torch.float64); cb = torch.as_tensor(F[:, b:b + 1], dtype=torch.float64)
        Xb = X[:, b * P:(b + 1) * P]
        Xb[:] = featurize(lb, cb, d["stream"], lb[train].mean(0), np.unique(d["stream"]), None)[0]
        del lb, cb
        v0 = float(np.einsum("ij,ij->i", Xb[train], Xb[train]).mean())
        fac[:, b] = stretch(Xb, d["stream"], v0)
    t1 = time.time()
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X -= mu; X /= sd
    h = LogisticRegression(C=C, max_iter=500).fit(X[train], d["y"][train], sample_weight=group_weights(d["subject"][train]))
    p = proba(h, X[held]); yh = d["y"][held]; del X
    us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
    assert np.array_equal(np.concatenate([u[2] for u in us]), yh), f"{name}: order mismatch with units()"
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, p=p, y=yh, stream=d["stream"][held], fac=fac[held], fac_train_mean=fac[train].mean(0), n_iter=h.n_iter_)
    os.replace(tmp, path)
    print(f"done {arm} {name}: features {t1 - t0:.0f}s, fit {time.time() - t1:.0f}s (n_iter {int(h.n_iter_.max())});"
          f" held stretch factor per band {np.round(fac[held].mean(0), 3).tolist()}", flush=True)


def score(un, arm):
    rows = []
    for scope, name, *_ in JOBS:
        p = OUT / arm / f"{name}.npz"
        if not p.exists(): continue
        z, z3, z2 = np.load(p), np.load(D3 / f"{name}.npz"), np.load(D2 / f"{name}.npz")
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        yy = np.concatenate([u[2] for u in us])
        assert all(np.array_equal(w["y"], yy) for w in (z, z3, z2)), f"{name}: order mismatch"
        for u in us:
            _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
            ms, nets, s3, d3, d2 = br["ms"], br["nets"], z["p"][sl], z3["p"][sl], z2["p"][sl]
            fuse = lambda q: equalise(q, st, 1.0, N0, False); sc = lambda q: cell_mean(y, q.argmax(1), st, ctx)
            V = {REF: sc(fuse(0.4 * d2 + 0.1 * ms + 0.5 * nets)), SWAP3: sc(fuse(0.4 * d3 + 0.1 * ms + 0.5 * nets)),
                 PRIMARY: sc(fuse(0.4 * s3 + 0.1 * ms + 0.5 * nets)),
                 "stretch3 alone": sc(s3), "delay3 alone": sc(d3), "delay alone (NB-102)": sc(d2),
                 "held stretch factor (mean)": float(z["fac"][sl].mean())}
            for v, s in V.items():
                rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows)
    if r.empty:
        print("nothing to score yet"); return
    tmp = OUT / f"results_{arm}.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / f"results_{arm}.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); g, f3 = {}, {}
    print(f"\n######## arm {arm}")
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if t.empty: continue
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string())
        m, up, n, se = paired(t, "stretch3 alone", "delay3 alone")
        print(f"  stretch3 alone vs delay3 alone {m:+.4f} (SE {se:.4f}) up {up}/{n}")
        if scope == "known" and n == 4:
            ok = m >= 0.01 and up >= 3
            print(f"STOP RULE (known, branch alone): {m:+.4f} (>= +0.01), up {up}/4 (>= 3) -> "
                  f"{'CONTINUE to all folds' if ok else 'STOP: NB-109 FAILS, closed'}")
        for v in (SWAP3, PRIMARY):
            m, up, n, se = paired(t, v, REF); g.setdefault(v, {})[scope] = (m, up, n)
            print(f"  {v:20s} vs NB-103 {m:+.4f} (SE {se:.4f}) up {up}/{n}")
        m, up, n, se = paired(t, PRIMARY, SWAP3); f3[scope] = m
        print(f"  {PRIMARY:20s} vs NB-104 swap3 {m:+.4f} (SE {se:.4f}) up {up}/{n}")
    if len(g.get(PRIMARY, {})) < 2 or len(r[r.scope == "loso"].unit.unique()) < 8:
        print("\nincomplete: not all units scored yet"); return
    line = gate_line(f"GATE [{PRIMARY} vs NB-103]", g[PRIMARY]["loso"], g[PRIMARY]["known"]); print(); print(line)
    print(gate_line("reference [NB-104 swap3 vs NB-103]", g[SWAP3]["loso"], g[SWAP3]["known"]))
    fold = f3["loso"] >= 0 and f3["known"] >= 0
    print(f"FOLD-IN vs NB-104 swap3: LOSO {f3['loso']:+.4f} (>= 0), known {f3['known']:+.4f} (>= 0) -> {'met' if fold else 'not met'}")
    ok = line.endswith("PASS") and fold
    nxt = ("confirm with --C 3e-4" if arm == "main" else "fold the stretch into the NB-104 package (--stretch)") if ok else "NB-104 package without stretch"
    print(f"\nDECISION [{arm}]: {'PASS' if ok else 'FAIL'} -> {nxt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="one unit: known (stop-rule run, first) or S<h>")
    ap.add_argument("--C", type=float, default=1e-3, help="1e-3 main; 3e-4 confirmation")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(); un = {u[1]: u for u in units()}
    arm = "main" if a.C == 1e-3 else f"C{a.C:g}"
    stretch_check(); print("stretch causality check: ok", flush=True)
    if not a.score_only:
        cache = {}
        for scope, name, splits, subj in JOBS:
            if a.only is None or a.only == name:
                run_unit(scope, name, splits, subj, cache, un, a.C, arm)
    score(un, arm)


if __name__ == "__main__":
    main()
