"""NB-143 stage 0: smaller re-centering prior (n0) for delay3 on shuffled streams (review idea D, 2026-11-20).

Basis: sealed sessions are no longer chronological (NB-141).  n0 = 30 (prior weight of the training reference in
the causal per-session re-centering) was tuned on chronological, drifting streams (NB-038).  In a shuffled stream
early windows are an unbiased sample of the session, so a smaller n0 may recover part of the first-30-window
deficit (NB-113: -0.035 / -0.071).

Same pipeline and seed-0 within-stream shuffle as NB-142 (delay3 features re-centred in shuffled order, LR C 1e-3,
subject-balanced); only the re-centering n0 changes: 5, 10 (n0 = 30 is NB-142's d3s, identical code path).
Members ms / nets stay as computed chronologically (AdaBN n0 change would need GPU re-inference; stage 1 only if
this passes).  Fusion: equalise(0.4 d3(n0) + 0.1 ms + 0.5 nets) with the decision-layer n0 30 (NB-110) and 10.
REF = NB-110s (n0 30 both).  Pre-declared PRIMARY: d3 n0 10, decision n0 30.  GATE A or B vs NB-110s.
Kill: no n0 variant >= +0.01 on both scopes.  Also reports the first-30-window score.
CPU (4 threads), about 3.5 GB RAM peak, about 30 min.  Resumable (npz per unit and n0), atomic.
"""
import os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_nb040_robust_session_reference_cv as rc  # noqa: E402
from run_nb040_robust_session_reference_cv import cell_mean, featurize  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402
from run_nb104_multilag_delay import load  # noqa: E402
from run_nb141_shuffled_stream_rescore import order  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-143"; NB142 = O / "NB-142"
C, SEED, N0S = 1e-3, 0, (5, 10)
REF, PRIMARY = "NB-110s", "d3 n0 10 | dec n0 30"


def run_unit(name, splits, subj, cache, n0):
    f = OUT / f"n0_{n0}" / f"{name}.npz"
    if f.exists():
        print("skip", n0, name, flush=True); return
    t0 = time.time()
    if splits not in cache:
        cache.clear(); cache[splits] = load(splits)
    d, F, logc = cache[splits]
    o = order(d["stream"], SEED); st = d["stream"][o]; y = d["y"][o]; sub = d["subject"][o]
    held = sub == subj if subj is not None else np.isin(st, (4, 5, 12, 13)); train = ~held
    rc.N0 = n0                                          # session_features reads the module global at call time
    D = F.shape[-1]; P = D * (D + 1) // 2; nb = F.shape[1]; X = np.empty((len(F), nb * P), dtype=np.float32)
    for b in range(nb):
        lb = torch.as_tensor(logc[o, b:b + 1], dtype=torch.float64); cb = torch.as_tensor(F[o, b:b + 1], dtype=torch.float64)
        X[:, b * P:(b + 1) * P] = featurize(lb, cb, st, lb[train].mean(0), np.unique(st), None)[0]; del lb, cb
    rc.N0 = 30
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X -= mu; X /= sd
    h = LogisticRegression(C=C, max_iter=500).fit(X[train], y[train], sample_weight=group_weights(sub[train]))
    p = np.zeros((held.sum(), 3)); p[:, h.classes_.astype(int)] = h.predict_proba(X[held]); del X
    held_ch = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13))
    pos = np.searchsorted(np.flatnonzero(held_ch), o[held]); assert np.array_equal(d["y"][held_ch][pos], y[held])
    f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_name(f"{name}.tmp.npz")
    np.savez(tmp, p=p, y=y[held], pos=pos); os.replace(tmp, f); print(f"done n0 {n0} {name}: {time.time() - t0:.0f}s", flush=True)


def main():
    cache = {}
    for scope, name, splits, subj in JOBS:                 # all n0 for one split before reloading
        for n0 in N0S:
            run_unit(name, splits, subj, cache, n0)
    cache.clear(); un = {u[1]: u for u in units()}; rows = []
    for scope, name, *_ in JOBS:
        z30 = np.load(NB142 / f"{name}.npz"); zs = {n0: np.load(OUT / f"n0_{n0}" / f"{name}.npz") for n0 in N0S}
        pos = z30["pos"]; us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
        for n0 in N0S:
            assert np.array_equal(zs[n0]["pos"], pos), f"{name}: shuffle differs from NB-142"
        D3 = {30: z30["d3s"], **{n0: zs[n0]["p"] for n0 in N0S}}
        cat = lambda f: np.concatenate([f(u) for u in us])
        Y, ST, CTX = cat(lambda u: u[2]), cat(lambda u: u[3]), cat(lambda u: u[4])
        MS, NETS = cat(lambda u: u[6]["ms"]), cat(lambda u: u[6]["nets"])
        for _, unit, *_r in us:
            st0 = _r[1][0]; j = np.flatnonzero(ST[pos] == st0)
            ys, sts, ctxs, ms, nets = Y[pos][j], ST[pos][j], CTX[pos][j], MS[pos][j], NETS[pos][j]
            sc = lambda p, m=slice(None): cell_mean(ys[m], p[m].argmax(1), sts[m], ctxs[m]); first = slice(0, 30)
            V = {}
            for n0, d3 in D3.items():
                raw = 0.4 * d3[j] + 0.1 * ms + 0.5 * nets
                for dn in (30, 10):
                    q = equalise(raw, sts, 1.0, dn, False); key = f"d3 n0 {n0} | dec n0 {dn}"
                    V[key] = sc(q); V[f"first30: {key}"] = sc(q, first)
                V[f"d3 n0 {n0} alone"] = sc(d3[j]); V[f"first30: d3 n0 {n0} alone"] = sc(d3[j], first)
            V[REF] = V["d3 n0 30 | dec n0 30"]
            rows += [dict(scope=scope, unit=unit, variant=k, score=s) for k, s in V.items()]
    r = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 220); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} ==")
        print(t.mean().round(4).to_string())
        for a in [c for c in t.columns if c.startswith("d3 n0") and "|" in c and c != "d3 n0 30 | dec n0 30"] + ["d3 n0 5 alone", "d3 n0 10 alone"]:
            b = REF if "|" in a else "d3 n0 30 alone"; dd = t[a] - t[b]; up = int((dd > 1e-12).sum())
            g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:24s} vs {b:16s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[PRIMARY]["loso"], g[PRIMARY]["known"]))
    best = max((k for k in g if "|" in k), key=lambda k: min(g[k]["loso"][0], g[k]["known"][0]))
    print(f"best variant {best}: LOSO {g[best]['loso'][0]:+.4f}, known {g[best]['known'][0]:+.4f} -> "
          f"{'pass' if min(g[best]['loso'][0], g[best]['known'][0]) >= 0.01 else 'KILL'} (kill bar +0.01 both)")


if __name__ == "__main__":
    main()
