"""NB-096: NB-095 with class-balanced pseudo-label selection and a later adaptation start.

NB-095 (causal pseudo-label refit of the covbal head) gained on unseen subjects late in each stream
(LOSO last two fifths +0.021 / +0.027; second halves 8/8) but failed the gate (W10: LOSO +0.013,
known -0.012).  NB-096a traced the harm to two mechanisms, not to wrong pseudo-labels (accuracy vs
gain corr +0.15):
  1. confident selection is class-skewed (largest class 0.56-0.66 of selected in 3 streams; those
     streams average -0.021 vs +0.005; corr -0.41), so the refit tilts covbal towards the easy class,
     while cues are exactly balanced by design;
  2. early refits on 20-60 windows hurt (LOSO second fifth -0.029).

Fixes (pre-declared, motivated by those mechanisms):
  - class-balanced selection: window t (pseudo-label c = argmax of the unadapted NB-087 output) is kept
    if its confidence is at or above the running (1 - frac) quantile of the confidences of windows
    pseudo-labelled c so far; the three classes get equal total weight;
  - later start: no refit before START windows; total session weight W * subject weight *
    min(1, n_kept / RAMP), split equally over classes, then equally over each class's kept windows;
    a refit needs >= 3 kept windows in every class.
Everything else as NB-095 (refit every K = 10 windows, warm start, fusion and prior equalisation as
NB-087; the head used at window t is fitted on windows < t only).

Primary (pre-declared): bal_W10_s60 (balanced, W 10, frac 0.5, START 60, RAMP 100).
Sensitivity (not promotable): bal_W3_s60; bal_W10_s0 (balancing only: START 0, RAMP 50);
unbal_W10_s60 (later start only, NB-095 selection and weighting).
Reference: NB-087 configuration.  NB-095 W10_top50 is shown for comparison.

Pre-declared gate (paired per unit; pass if either holds):
  A: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
  B: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.
CPU only (4 threads), about 1.5 GB RAM.  Resumable: one npz per unit in outputs/NB-096, atomic.
"""
import argparse, copy, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean, featurize, log_cov_all  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN, N0, load, proba, OUT as OUT95  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-096"
PRIMARY = "bal_W10_s60"
VARIANTS = {  # name: (balanced, W, frac, K, START, RAMP)
    "bal_W10_s60": (True, 10.0, 0.5, 10, 60, 100),
    "bal_W3_s60": (True, 3.0, 0.5, 10, 60, 100),
    "bal_W10_s0": (True, 10.0, 0.5, 10, 0, 50),
    "unbal_W10_s60": (False, 10.0, 0.5, 10, 60, 100),
}


def session_weights(sel_y, W, subj_w, balanced, ramp):
    """Weights of the kept windows: total W * subj_w * min(1, n / ramp); balanced splits it per class."""
    y = np.asarray(sel_y); total = W * subj_w * min(1.0, len(y) / ramp)
    if not balanced:
        return np.full(len(y), total / len(y))
    counts = np.bincount(y, minlength=3)
    return total / 3.0 / counts[y]


def adapt_stream(h0, Xs, rest, q87, Xtr, ytr, wtr, subj_w, balanced, W, frac, K, start, ramp):
    """Causal pass over one stream; returns adapted covbal probabilities and equalised fused output."""
    n = len(Xs); cb = np.empty((n, 3)); q = np.empty((n, 3)); acc = np.full(3, N0 / 3.0)
    h = copy.deepcopy(h0); h.set_params(warm_start=True)
    confs = [[], [], []] if balanced else [[]]; sel_x, sel_y = [], []; block = None
    for t in range(n):
        if t % K == 0:
            counts = np.bincount(np.asarray(sel_y, int), minlength=3)
            ready = counts.min() >= 3 if balanced else (len(sel_y) >= 6 and (counts > 0).sum() >= 2)
            if t > 0 and t >= start and ready:
                wa = session_weights(sel_y, W, subj_w, balanced, ramp)
                h.fit(np.vstack([Xtr, np.asarray(sel_x)]), np.concatenate([ytr, sel_y]), np.concatenate([wtr, wa]))
            block = proba(h, Xs[t:t + K])
        cb[t] = block[t % K]
        H = 0.4 * cb[t] + rest[t]
        acc += H; z = np.log(np.clip(H, 1e-9, 1.0)) - np.log(3.0 * acc / (N0 + t + 1))
        e = np.exp(z - z.max()); q[t] = e / e.sum()
        c = int(q87[t].argmax()); pool = confs[c] if balanced else confs[0]
        pool.append(q87[t].max())
        if q87[t].max() >= np.quantile(pool, 1 - frac):
            sel_x.append(Xs[t]); sel_y.append(c)
    return cb, q


def run_unit(scope, name, splits, subj, cache, un):
    path = OUT / f"{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    t0 = time.time()
    if splits not in cache:
        cache.clear(); d = load(splits); cache[splits] = (d, log_cov_all(d["cov"]))
    d, logc_np = cache[splits]
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13))
    train = ~held
    logc = torch.as_tensor(logc_np, dtype=torch.float64); cov = torch.as_tensor(d["cov"], dtype=torch.float64)
    X = featurize(logc, cov, d["stream"], logc[train].mean(0), np.unique(d["stream"]), None)[0]
    del logc, cov
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X = (X - mu) / sd
    ytr = d["y"][train]; wtr = group_weights(d["subject"][train]); subj_w = wtr.sum() / len(np.unique(d["subject"][train]))
    h0 = LogisticRegression(C=1e-3, max_iter=500).fit(X[train], ytr, sample_weight=wtr)
    Xh, hs, yh = X[held], d["stream"][held], d["y"][held]
    us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
    assert np.array_equal(np.concatenate([u[2] for u in us]), yh), f"{name}: order mismatch"
    covbal_saved = np.concatenate([u[6]["covbal"] for u in us])
    p0 = proba(h0, Xh)
    assert np.abs(p0 - covbal_saved).max() < 1e-4, f"{name}: covbal not reproduced ({np.abs(p0 - covbal_saved).max():.2e})"
    rest = np.concatenate([u[6]["H"] - 0.4 * u[6]["covbal"] for u in us])
    q87 = np.concatenate([equalise(u[6]["H"], u[3], 1.0, N0, False) for u in us])
    res = dict(y=yh, stream=hs, q87=q87)
    for v, (bal, W, frac, K, start, ramp) in VARIANTS.items():
        cb, q = np.empty_like(p0), np.empty_like(p0)
        for s in np.unique(hs):
            i = np.flatnonzero(hs == s)
            cb[i], q[i] = adapt_stream(h0, Xh[i], rest[i], q87[i], X[train], ytr, wtr, subj_w, bal, W, frac, K, start, ramp)
        res[f"cb_{v}"], res[f"q_{v}"] = cb, q
        print(f"  {name} {v} {time.time() - t0:.0f}s", flush=True)
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
    print("done", name, f"{time.time() - t0:.0f}s", flush=True)


def score(un):
    rows = []; cols = ["NB-087", "NB-095 W10_top50"] + list(VARIANTS)
    for scope, name, *_ in JOBS:
        p = OUT / f"{name}.npz"
        if not p.exists(): continue
        z = np.load(p); z95 = np.load(OUT95 / f"{name}.npz")
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        for u in us:
            _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
            assert np.array_equal(z["y"][sl], y) and np.allclose(z["q87"][sl], equalise(br["H"], st, 1.0, N0, False))
            B = np.zeros(len(y), bool)
            for s in np.unique(st):
                i = np.flatnonzero(st == s); B[i[len(i) // 2:]] = True
            for v in cols:
                q = z["q87"][sl] if v == "NB-087" else z95["q_W10_top50"][sl] if v.startswith("NB-095") else z[f"q_{v}"][sl]
                rows.append(dict(scope=scope, unit=unit, variant=v, score=cell_mean(y, q.argmax(1), st, ctx),
                                 second_half=cell_mean(y[B], q[B].argmax(1), st[B], ctx[B])))
    r = pd.DataFrame(rows); tmp = OUT / "results_nb096.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb096.csv")
    pd.set_option("display.width", 220); gate = {}
    for scope in ("loso", "known"):
        g = r[r.scope == scope]
        if g.empty: continue
        t = g.pivot(index="unit", columns="variant", values="score")[cols]
        t2 = g.pivot(index="unit", columns="variant", values="second_half")[cols]
        print(f"\n== {scope} (n = {len(t)}), whole streams =="); print(t.round(4).to_string())
        for v in cols[1:]:
            dd, d2 = t[v] - t["NB-087"], t2[v] - t2["NB-087"]
            print(f"  {v:18s} whole {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {(dd > 0).sum()}/{len(dd)}"
                  f"   second half {d2.mean():+.4f} up {(d2 > 0).sum()}/{len(d2)}")
            if v == PRIMARY: gate[scope] = (dd.mean(), int((dd > 0).sum()), len(dd))
    if len(gate) == 2:
        lo, kn = gate["loso"], gate["known"]
        a = lo[0] >= 0.02 and lo[1] >= 5 and kn[0] >= -0.01
        b = lo[0] >= -0.01 and kn[0] >= 0.02 and kn[1] >= 3
        print(f"\nGATE ({PRIMARY}): LOSO {lo[0]:+.4f} up {lo[1]}/{lo[2]}, known {kn[0]:+.4f} up {kn[1]}/{kn[2]}"
              f" -> A {'pass' if a else 'fail'}, B {'pass' if b else 'fail'} -> {'PASS' if a or b else 'FAIL'}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--score-only", action="store_true"); ap.add_argument("--only", default=None)
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    un = {u[1]: u for u in units()}
    if not a.score_only:
        cache = {}
        for scope, name, splits, subj in JOBS:
            if a.only is None or a.only == name:
                run_unit(scope, name, splits, subj, cache, un)
    score(un)


if __name__ == "__main__":
    main()
