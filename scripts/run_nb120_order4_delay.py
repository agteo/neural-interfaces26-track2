"""NB-120: order-4 delay-embedded covariance branch (164 x 164) in place of order 3 (NB-104 / NB-110).

Order 2 -> 3 (NB-103 -> NB-104) gave LOSO +0.004, known +0.009.  NB-120 tests whether the trend continues:
[x(t); x(t + lag); x(t + 2 lag); x(t + 3 lag)], same lags per band (12, 5, 3, 2, 1, 1, 1), OAS 164 x 164
(cache: build_nb101_feature_cache.py --feature delay4).  Branch otherwise identical to NB-104 (matrix
log, causal re-centring, standardise, LR C 1e-3, subject-balanced weights).  7 x 13,530 = 94,710 dims.

Memory-light: the cache is memory-mapped and matrix logs are computed per band (no full log array).
RAM about 5.5-6 GB peak (features 2.0 GB float64 + the head's training copy 1.8 GB + one band 1.2 GB).
CPU (4 threads), about 35-50 min for all units.  Resumable: one npz per unit, atomic.

Pre-declared.  Reference: NB-110 = NB-104 swap3 = equalise(0.4 delay3 + 0.1 ms + 0.5 nets).
  PRIMARY   swap4 = equalise(0.4 delay4 + 0.1 ms + 0.5 nets), gamma 1, n0 30.
  GATE      A or B vs NB-110 -> candidate (user decision).
  NON-INFERIOR (replace delay3 in the packages without a gate pass, as NB-104's selection rule):
            LOSO >= +0.005 and known >= 0 vs NB-110 -> user decision.
  Sensitivity (not promotable): delay4 alone vs delay3 alone; NB-116b stack with delay4 (same T 1.486) vs
  NB-116b.
"""
import argparse, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean, featurize, matrix_log  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb085_cell_diagnostic import meta, units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN, proba  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402
from run_nb104_multilag_delay import paired  # noqa: E402
from run_nb115_delay_temperature import temper  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
FEAT, META = O / "NB-101/feat_delay4.npy", O / "NB-101/feat_delay4_meta.npz"
OUT = O / "NB-120"; BR = OUT / "delay4"; D3 = O / "NB-104/delay3"
T116B = 1.4863104998135215
REF, PRIMARY, B116, B116_4 = "NB-110 (swap3)", "swap4 (primary)", "NB-116b", "NB-116b with delay4"


def rows_for(splits):
    z = np.load(META); keep = np.isin(z["split"], splits); m = meta(splits)
    for n in ("y", "subject", "stream", "run"):
        assert np.array_equal(z[n][keep], m[n]), f"delay4 {splits}: {n} order differs from the NB-085 meta"
    return np.flatnonzero(keep), {n: z[n][keep] for n in ("y", "subject", "stream")}


def run_unit(scope, name, splits, subj, un):
    path = BR / f"{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    t0 = time.time(); rows, d = rows_for(splits); F = np.load(FEAT, mmap_mode="r")
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13))
    train = ~held; D = F.shape[-1]; P = D * (D + 1) // 2; nb = F.shape[1]
    X = np.empty((len(rows), nb * P))
    for b in range(nb):
        cb = torch.as_tensor(np.asarray(F[rows, b]), dtype=torch.float64)
        lb = torch.cat([matrix_log(cb[i:i + 128]) for i in range(0, len(cb), 128)])
        X[:, b * P:(b + 1) * P] = featurize(lb[:, None], cb[:, None], d["stream"], lb[train][:, None].mean(0), np.unique(d["stream"]), None)[0]
        del cb, lb
        print(f"  {name} band {b}: {time.time() - t0:.0f}s", flush=True)
    t1 = time.time()
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X -= mu; X /= sd
    h = LogisticRegression(C=1e-3, max_iter=500).fit(X[train], d["y"][train], sample_weight=group_weights(d["subject"][train]))
    p = proba(h, X[held]); yh = d["y"][held]; del X
    us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
    assert np.array_equal(np.concatenate([u[2] for u in us]), yh), f"{name}: order mismatch with units()"
    BR.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, p=p, y=yh, stream=d["stream"][held], n_iter=h.n_iter_); os.replace(tmp, path)
    print(f"done delay4 {name}: features {t1 - t0:.0f}s, fit {time.time() - t1:.0f}s (n_iter {int(h.n_iter_.max())}), dim {len(mu)}", flush=True)


def score(un):
    rows = []
    for scope, name, *_ in JOBS:
        p = BR / f"{name}.npz"
        if not p.exists(): continue
        z, z3 = np.load(p), np.load(D3 / f"{name}.npz")
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        assert np.array_equal(z["y"], z3["y"]), f"{name}: order mismatch"
        for u in us:
            _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
            d4, d3 = z["p"][sl], z3["p"][sl]; assert np.array_equal(z["y"][sl], y)
            H = lambda c: 0.4 * c + 0.1 * br["ms"] + 0.5 * br["nets"]; sc = lambda q: cell_mean(y, q.argmax(1), st, ctx)
            eq = lambda c: equalise(H(c), st, 1.0, 30, False); urn = lambda q: apply(q, st, run, "sched", 1.0)
            V = {REF: sc(eq(d3)), PRIMARY: sc(eq(d4)), "delay4 alone": sc(d4), "delay3 alone": sc(d3),
                 B116: sc(urn(eq(temper(d3, T116B)))), B116_4: sc(urn(eq(temper(d4, T116B))))}
            for v, s in V.items():
                rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows)
    if r.empty:
        print("nothing to score yet"); return
    tmp = OUT / "results_nb120.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb120.csv")
    pd.set_option("display.width", 250); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if t.empty: continue
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string())
        for a, b in ((PRIMARY, REF), ("delay4 alone", "delay3 alone"), (B116_4, B116)):
            m, up, n, se = paired(t, a, b); g.setdefault(a, {})[scope] = (m, up, n)
            print(f"  {a:22s} vs {b:15s} {m:+.4f} (SE {se:.4f}) up {up}/{n}")
    if len(g.get(PRIMARY, {})) < 2 or g[PRIMARY]["loso"][2] < 8:
        print("\nincomplete: not all units scored yet"); return
    line = gate_line(f"GATE [{PRIMARY} vs {REF}]", g[PRIMARY]["loso"], g[PRIMARY]["known"]); print(); print(line)
    ni = g[PRIMARY]["loso"][0] >= 0.005 and g[PRIMARY]["known"][0] >= 0
    print(f"NON-INFERIOR (LOSO >= +0.005, known >= 0): {'met' if ni else 'not met'}")
    print(f"DECISION: {'candidate -> user decision (repackage with delay4)' if line.endswith('PASS') or ni else 'NB-120 FAILS; delay3 packages stand'}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=None); ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(); un = {u[1]: u for u in units()}
    assert FEAT.exists(), "build the cache first: build_nb101_feature_cache.py --feature delay4"
    if not a.score_only:
        for scope, name, splits, subj in JOBS:
            if a.only is None or a.only == name:
                run_unit(scope, name, splits, subj, un)
    score(un)


if __name__ == "__main__":
    main()
