"""NB-095b (analysis only): upper bound for label-driven session adaptation in covbal's own feature space (analysis only).
Per held stream: first chronological half A gets TRUE labels; the covbal head is refit on source +
A (A weighted as W subjects); scored on the second half B, alone and inside the NB-087 fusion.
Also a pseudo-label version (A labelled by NB-087's own predictions, top-50% confident)."""
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np, pandas as pd, torch
torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sklearn.linear_model import LogisticRegression
from run_nb040_robust_session_reference_cv import cell_mean, featurize, log_cov_all
from run_nb048_head_screen_cv import group_weights
from run_nb085_cell_diagnostic import units
from run_nb086_causal_prior_equalisation import equalise
OUT = ROOT / "tracks/bci_decoding/outputs/NB-095b"; OUT.mkdir(parents=True, exist_ok=True)
O = ROOT / "tracks/bci_decoding/outputs"
WS = (1.0, 3.0)

def load(splits):
    z = np.load(O / "NB-036/oas_cov_run.npz")
    d = {n: np.concatenate([z[f"{s}_{n}"] for s in splits]) for n in ("cov", "y", "subject", "record", "stream", "context", "onset", "run")}
    key = np.rec.fromarrays([d["subject"], d["record"], d["stream"], d["run"], np.round(d["onset"], 4)], names="subject,record,stream,run,onset")
    o = np.argsort(key, order=("subject", "record", "stream", "run", "onset")); d = {n: v[o] for n, v in d.items()}
    o = np.lexsort((d["onset"], d["run"], d["stream"])); return {n: v[o] for n, v in d.items()}

def fit(X, y, w):
    h = LogisticRegression(C=1e-3, max_iter=500).fit(X, y, sample_weight=w); return h

def proba(h, X):
    p = np.zeros((len(X), 3)); p[:, h.classes_.astype(int)] = h.predict_proba(X); return p

UN = {u[1]: u for u in units()}
jobs = [("loso", f"S{h}", ("train", "val"), None, h) for h in (0, 1, 2, 4, 5, 6, 7, 9)] + [("known", "known", ("train", "val", "test"), (4, 5, 12, 13), None)]
cache = {}
for scope, name, splits, held_streams, subj in jobs:
    path = OUT / f"{name}.npz"
    if path.exists(): print("skip", name); continue
    t0 = time.time()
    if splits not in cache:
        cache.clear(); d = load(splits); logc_np = log_cov_all(d["cov"]); cache[splits] = (d, logc_np)
    d, logc_np = cache[splits]
    train = d["subject"] != subj if held_streams is None else ~np.isin(d["stream"], held_streams)
    held = ~train
    logc = torch.as_tensor(logc_np, dtype=torch.float64); cov = torch.as_tensor(d["cov"], dtype=torch.float64)
    ref = logc[train].mean(0)
    X = featurize(logc, cov, d["stream"], ref, np.unique(d["stream"]), None)[0]
    del logc, cov
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X = (X - mu) / sd
    wt = group_weights(d["subject"][train]); subj_w = wt.sum() / len(np.unique(d["subject"][train]))
    h0 = fit(X[train], d["y"][train], wt); p0 = proba(h0, X[held])
    res = dict(p0=p0, y=d["y"][held], stream=d["stream"][held])
    hs = d["stream"][held]; Xh = X[held]; yh = d["y"][held]
    # NB-087 predictions for pseudo-labels (match units order)
    us = [UN[name]] if scope == "loso" else [UN[s] for s in ("P04 s2", "P04 s3", "P10 s2", "P10 s3")]
    q87 = np.concatenate([equalise(u[6]["H"], u[3], 1.0, 30, False) for u in us])
    assert np.array_equal(np.concatenate([u[2] for u in us]), yh), "order mismatch"
    for s in np.unique(hs):
        i = np.flatnonzero(hs == s); A, B = i[: len(i) // 2], i[len(i) // 2:]
        for lab in ("true", "pseudo"):
            if lab == "true": ya, keep = yh[A], np.ones(len(A), bool)
            else:
                c = q87[A].max(1); ya, keep = q87[A].argmax(1), c >= np.median(c)
            for W in WS:
                wa = np.full(keep.sum(), W * subj_w / keep.sum())
                h = fit(np.vstack([X[train], Xh[A][keep]]), np.concatenate([d["y"][train], ya[keep]]), np.concatenate([wt, wa]))
                k = f"p_{lab}_W{W:g}"; res.setdefault(k, p0.copy()); res[k][B] = proba(h, Xh[B])
        res.setdefault("isB", np.zeros(len(hs), bool)); res["isB"][B] = True
    np.savez(path, **res); print(name, f"{time.time() - t0:.0f}s", flush=True)
    del X

# ---- score on second halves ----
rows = []
for scope, name, *_ in jobs:
    z = np.load(OUT / f"{name}.npz")
    us = [UN[name]] if scope == "loso" else [UN[s] for s in ("P04 s2", "P04 s3", "P10 s2", "P10 s3")]
    off = 0
    for u in us:
        n = len(u[2]); sl = slice(off, off + n); off += n
        _, unit, y, st, ctx, run, br = u; B = z["isB"][sl]
        saved = br["covbal"]; corr = np.corrcoef(saved.ravel(), z["p0"][sl].ravel())[0, 1]
        rest = br["H"] - 0.4 * saved
        sc = lambda pred: cell_mean(y[B], pred[B], st[B], ctx[B])
        r = dict(scope=scope, unit=unit, repro_corr=corr)
        for k in [k for k in z.files if k.startswith("p")]:
            cb = z[k][sl]; r[f"covbal:{k}"] = sc(cb.argmax(1))
            r[f"fused:{k}"] = sc(equalise(0.4 * cb + rest, st, 1.0, 30, False).argmax(1))
        rows.append(r)
r = pd.DataFrame(rows); r.to_csv(OUT / "results.csv", index=False)
pd.set_option("display.width", 250)
print(r[["scope", "unit", "repro_corr"]].round(4).to_string(index=False))
for scope, g in r.groupby("scope"):
    print(f"\n== {scope}: second-half score, delta vs unadapted (mean, up/n) ==")
    for kind in ("covbal", "fused"):
        base = g[f"{kind}:p0"]; print(f"  {kind}:p0 mean {base.mean():.4f}")
        for c in [c for c in g.columns if c.startswith(kind + ":p_")]:
            dd = g[c] - base; print(f"    {c:24s} {dd.mean():+.4f}  {(dd > 0).sum()}/{len(dd)}")
