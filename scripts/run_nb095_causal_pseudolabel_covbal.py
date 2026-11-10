"""NB-095: causal pseudo-label adaptation of the covbal head inside the NB-087 fusion.

NB-095b showed that refitting covbal's logistic head on source + a session's labelled first half lifts
the fused NB-087 output on the second half by +0.043 to +0.057 LOSO (8/8) with TRUE labels, and by
+0.013 LOSO (6/8) / +0.020 known (3/4) with NB-087's own confident predictions as labels.  NB-095 is
the deployable, causal version:

  for each held stream, windows in acquisition order, state reset per stream:
    covbal_t = current head on window t's tangent features (causal session reference, as NB-065)
    H_t      = 0.4 covbal_t + 0.1 ms/msa + 0.5 nets (AdaBN n0 30; unchanged)
    q_t      = causal prior equalisation of H (gamma 1, n0 30, raw; NB-087)       -> prediction
    pseudo-label of window t = argmax of the label source; it is selected if its confidence is at or
    above the running (1 - frac) quantile of the stream's confidences so far
    every K windows: refit the head (warm start) on the source windows (subject-balanced weights) plus
    the selected windows, each weighted W * subject_weight / max(n_selected, RAMP); used from the
    next window on.

Label-free and causal: the head used at window t is fitted on windows < t only.
Primary (pre-declared): W 3, frac 0.5, K 10, RAMP 50, label source = unadapted NB-087 output.
Sensitivity (not promotable): W 10; frac 0.3; label source = the adapted output itself (relabel).
Reference: NB-087 configuration.  Scored on whole streams (official metric); second-half scores are
also printed for comparison with NB-095b.

Pre-declared gate (paired per unit; pass if either holds):
  A: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
  B: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.
CPU only (4 threads), about 1.5 GB RAM.  Resumable: one npz per unit in outputs/NB-095, atomic.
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

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-095"
KNOWN = ("P04 s2", "P04 s3", "P10 s2", "P10 s3")
N0, RAMP = 30, 50
PRIMARY = "W3_top50"
VARIANTS = {  # name: (W, frac, K, relabel)
    "W3_top50": (3.0, 0.5, 10, False),
    "W10_top50": (10.0, 0.5, 10, False),
    "W3_top30": (3.0, 0.3, 10, False),
    "W3_top50_relabel": (3.0, 0.5, 10, True),
}
JOBS = [("loso", f"S{h}", ("train", "val"), h) for h in (0, 1, 2, 4, 5, 6, 7, 9)] + [("known", "known", ("train", "val", "test"), None)]


def load(splits):
    """Covariance cache in the exact window order of load_joined / load_all (NB-085 meta)."""
    z = np.load(O / "NB-036/oas_cov_run.npz")
    d = {n: np.concatenate([z[f"{s}_{n}"] for s in splits]) for n in ("cov", "y", "subject", "record", "stream", "context", "onset", "run")}
    key = np.rec.fromarrays([d["subject"], d["record"], d["stream"], d["run"], np.round(d["onset"], 4)], names="subject,record,stream,run,onset")
    o = np.argsort(key, order=("subject", "record", "stream", "run", "onset")); d = {n: v[o] for n, v in d.items()}
    o = np.lexsort((d["onset"], d["run"], d["stream"])); return {n: v[o] for n, v in d.items()}


def proba(h, X):
    p = np.zeros((len(X), 3)); p[:, h.classes_.astype(int)] = h.predict_proba(X); return p


def adapt_stream(h0, Xs, rest, q87, Xtr, ytr, wtr, subj_w, W, frac, K, relabel):
    """Causal pass over one stream; returns adapted covbal probabilities and equalised fused output."""
    n = len(Xs); cb = np.empty((n, 3)); q = np.empty((n, 3)); acc = np.full(3, N0 / 3.0)
    h = copy.deepcopy(h0); h.set_params(warm_start=True)
    confs, sel_x, sel_y = [], [], []; block = None
    for t in range(n):
        if t % K == 0:
            if t > 0 and len(sel_y) >= 6 and len(set(sel_y)) >= 2:
                wa = np.full(len(sel_y), W * subj_w / max(len(sel_y), RAMP))
                h.fit(np.vstack([Xtr, np.asarray(sel_x)]), np.concatenate([ytr, sel_y]), np.concatenate([wtr, wa]))
            block = proba(h, Xs[t:t + K])
        cb[t] = block[t % K]
        H = 0.4 * cb[t] + rest[t]
        acc += H; z = np.log(np.clip(H, 1e-9, 1.0)) - np.log(3.0 * acc / (N0 + t + 1))
        e = np.exp(z - z.max()); q[t] = e / e.sum()
        src = q[t] if relabel else q87[t]
        confs.append(src.max())
        if src.max() >= np.quantile(confs, 1 - frac):
            sel_x.append(Xs[t]); sel_y.append(int(src.argmax()))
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
    for v, (W, frac, K, relabel) in VARIANTS.items():
        cb, q = np.empty_like(p0), np.empty_like(p0)
        for s in np.unique(hs):
            i = np.flatnonzero(hs == s)
            cb[i], q[i] = adapt_stream(h0, Xh[i], rest[i], q87[i], X[train], ytr, wtr, subj_w, W, frac, K, relabel)
        res[f"cb_{v}"], res[f"q_{v}"] = cb, q
        print(f"  {name} {v} {time.time() - t0:.0f}s", flush=True)
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
    print("done", name, f"{time.time() - t0:.0f}s", flush=True)


def score(un):
    rows = []
    for scope, name, *_ in JOBS:
        p = OUT / f"{name}.npz"
        if not p.exists(): continue
        z = np.load(p); us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        for u in us:
            _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
            assert np.array_equal(z["y"][sl], y)
            B = np.zeros(len(y), bool)
            for s in np.unique(st):
                i = np.flatnonzero(st == s); B[i[len(i) // 2:]] = True
            assert np.allclose(z["q87"][sl], equalise(br["H"], st, 1.0, N0, False))
            for v in ["NB-087"] + list(VARIANTS):
                q = z["q87"][sl] if v == "NB-087" else z[f"q_{v}"][sl]
                rows.append(dict(scope=scope, unit=unit, variant=v, score=cell_mean(y, q.argmax(1), st, ctx),
                                 second_half=cell_mean(y[B], q[B].argmax(1), st[B], ctx[B])))
    r = pd.DataFrame(rows); tmp = OUT / "results_nb095.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb095.csv")
    pd.set_option("display.width", 220); gate = {}
    for scope in ("loso", "known"):
        g = r[r.scope == scope]
        if g.empty: continue
        t = g.pivot(index="unit", columns="variant", values="score"); t2 = g.pivot(index="unit", columns="variant", values="second_half")
        print(f"\n== {scope} (n = {len(t)}), whole streams =="); print(t.round(4).to_string())
        for v in VARIANTS:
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
