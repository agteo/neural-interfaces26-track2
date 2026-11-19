"""NB-133 stage 0: is per-interface adaptation worth anything, and is the interface detectable?  (research 2026-11-19, idea 2)

Basis: Dreyer & Lotte multi-context protocol / the PROTEUS design: each session interleaves Graz and BrainHero runs
(run 1 != run 2, 3 runs each).  Our per-session re-centering pools both interfaces; if the interfaces shift the EEG
differently, re-centering per (session, interface) should help, but only if the interface can be recovered label-free.

Light model only (NB-036 OAS cache, 7 bands x 41 ch, 6,027 tangent dims; < 1 GB RAM), LR C 1e-3 subject-balanced:
  A  PAYOFF (oracle, true interface):  causal re-centering per session (ref) vs per (session, interface) (ora).
     Plus score-level on the real stack: NB-116 with equalise grouped per (session, true interface).
  B  DETECTABILITY (label-free for the held unit): context LR on per-session re-centered tangent features, trained
     on training subjects only; window AUC and run-level accuracy (mean log-odds over the run, and over its first 5).
  C  GROUPING without names (deployable shape): run 1 -> group A, run 2 -> group B (they always differ); each later
     run is assigned to the group whose running mean (tangent, re-centered) is nearer, using the run's first 5
     windows; accuracy = correct same/different assignment.
Pre-declared: stage 1 (delay3 per-interface re-centering with a detected interface) only if
  A ora - ref >= +0.02 LOSO (light model alone, >= 5/8 up) or score-level >= +0.01, AND (B or C) run accuracy >= 0.85.
CPU (4 threads), about 0.6 GB RAM, 9 x 3 small fits, about 5-10 min.  Resumable (npz per unit), atomic.
"""
import os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean, featurize, log_cov_all  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb085_cell_diagnostic import COV_CACHE, units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN, proba  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-133"; D3 = O / "NB-104/delay3"
C, K5 = 1e-3, 5


def load(splits):
    """OAS cache rows in the NB-085 meta order (same sort as run_nb085.meta), with covariances."""
    z = np.load(COV_CACHE)
    d = {n: np.concatenate([z[f"{s}_{n}"] for s in splits]) for n in ("y", "subject", "record", "stream", "context", "onset", "run", "cov")}
    key = np.rec.fromarrays([d["subject"], d["record"], d["stream"], d["run"], np.round(d["onset"], 4)], names="subject,record,stream,run,onset")
    o = np.argsort(key, order=("subject", "record", "stream", "run", "onset")); d = {n: v[o] for n, v in d.items()}
    o = np.lexsort((d["onset"], d["run"], d["stream"])); d = {n: v[o] for n, v in d.items()}
    cov = torch.as_tensor(d.pop("cov"), dtype=torch.float64)
    return d, cov, torch.as_tensor(log_cov_all(cov), dtype=torch.float64)


def feats(logc, cov, key, train):
    return featurize(logc, cov, key, logc[train].mean(0), list(dict.fromkeys(key.tolist())), None)[0]


def std_fit(X, y, train, w):
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; Xs = (X - mu) / sd
    return LogisticRegression(C=C, max_iter=500).fit(Xs[train], y[train], sample_weight=w), Xs


def grouping(X, st, run, ctx):
    """Label-free: run1 -> A, run2 -> B, later runs by first-K5-window mean distance to running group means."""
    ok = []
    for s in np.unique(st):
        m = st == s; Xs, r, c = X[m], run[m], ctx[m]; rs = np.unique(r)
        G = {0: [Xs[r == rs[0]]], 1: [Xs[r == rs[1]]]}; truth = {0: c[r == rs[0]][0], 1: c[r == rs[1]][0]}
        for q in rs[2:]:
            xq = Xs[r == q]; v = xq[:K5].mean(0)
            g = int(np.argmin([np.linalg.norm(v - np.concatenate(G[k]).mean(0)) for k in (0, 1)]))
            ok.append(truth[g] == c[r == q][0]); G[g].append(xq)
    return ok


def run_unit(name, splits, subj, cache):
    f = OUT / f"{name}.npz"
    if f.exists():
        print("skip", name, flush=True); return
    t0 = time.time()
    if splits not in cache:
        cache.clear(); cache[splits] = load(splits)
    d, cov, logc = cache[splits]
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13)); train = ~held
    w = group_weights(d["subject"][train]); comp = d["stream"] * 10 + d["context"]
    Xr = feats(logc, cov, d["stream"], train); Xo = feats(logc, cov, comp, train)
    hr, Xrs = std_fit(Xr, d["y"], train, w); ho, Xos = std_fit(Xo, d["y"], train, w)
    hc, _ = std_fit(Xr, d["context"], train, w)
    lo = hc.decision_function(Xrs[held])
    ok = grouping(Xrs[held], d["stream"][held], d["run"][held], d["context"][held])
    tmp = OUT / f"{name}.tmp.npz"
    np.savez(tmp, pr=proba(hr, Xrs[held]), po=proba(ho, Xos[held]), lo=lo, y=d["y"][held], st=d["stream"][held],
             ctx=d["context"][held], run=d["run"][held], grp=np.array(ok, bool))
    os.replace(tmp, f); print(f"done {name}: {time.time() - t0:.0f}s", flush=True)


def run_level(lo, st, run, ctx, k=None):
    acc = []
    for s in np.unique(st):
        for q in np.unique(run[st == s]):
            m = (st == s) & (run == q); v = lo[m][:k] if k else lo[m]
            acc.append(int(v.mean() > 0) == ctx[m][0])
    return acc


def main():
    OUT.mkdir(parents=True, exist_ok=True); cache = {}
    for scope, name, splits, subj in JOBS:
        run_unit(name, splits, subj, cache)
    cache.clear(); un = {u[1]: u for u in units()}; rows = []; det = []
    for scope, name, *_ in JOBS:
        z = np.load(OUT / f"{name}.npz"); z3 = np.load(D3 / f"{name}.npz")["p"]
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        assert np.array_equal(np.concatenate([u[2] for u in us]), z["y"]), f"{name}: order mismatch"
        det.append(dict(scope=scope, unit=name, auc=roc_auc_score(z["ctx"], z["lo"]),
                        run_full=np.mean(run_level(z["lo"], z["st"], z["run"], z["ctx"])),
                        run_first5=np.mean(run_level(z["lo"], z["st"], z["run"], z["ctx"], K5)),
                        grouping=z["grp"].mean()))
        for u in us:
            _, unit, y, st, ctx, run, br = u; n = len(y); sl = slice(off, off + n); off += n
            assert np.array_equal(ctx, z["ctx"][sl])
            sc = lambda p: cell_mean(y, p.argmax(1), st, ctx); comp = st * 10 + ctx
            raw = 0.4 * z3[sl] + 0.1 * br["ms"] + 0.5 * br["nets"]
            V = {"light ref": sc(z["pr"][sl]), "light ora": sc(z["po"][sl]),
                 "NB-116": sc(apply(equalise(raw, st, 1.0, 30, False), st, run, "sched", 1.0)),
                 "NB-116 eq/ctx ora": sc(apply(equalise(raw, comp, 1.0, 30, False), st, run, "sched", 1.0))}
            for k, s in V.items():
                rows.append(dict(scope=scope, unit=unit, variant=k, score=s))
    r = pd.DataFrame(rows); r.to_csv(OUT / "results.csv.tmp", index=False); os.replace(OUT / "results.csv.tmp", OUT / "results.csv")
    dt = pd.DataFrame(det); dt.to_csv(OUT / "detect.csv.tmp", index=False); os.replace(OUT / "detect.csv.tmp", OUT / "detect.csv")
    pd.set_option("display.width", 220); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.round(4).to_string())
        for a, b in (("light ora", "light ref"), ("NB-116 eq/ctx ora", "NB-116")):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:18s} vs {b:9s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
    print("\n== detectability (held unit, label-free) =="); print(dt.round(3).to_string(index=False))
    lo_ = dt[dt.scope == "loso"]; print(f"  LOSO mean: AUC {lo_.auc.mean():.3f}, run full {lo_.run_full.mean():.3f}, "
                                        f"run first5 {lo_.run_first5.mean():.3f}, grouping {lo_.grouping.mean():.3f}")
    pay = (g["light ora"]["loso"][0] >= 0.02 and g["light ora"]["loso"][1] >= 5) or g["NB-116 eq/ctx ora"]["loso"][0] >= 0.01
    dok = max(lo_.run_first5.mean(), lo_.grouping.mean()) >= 0.85
    print(f"\nSTAGE 0: payoff {'YES' if pay else 'no'}, detectable {'YES' if dok else 'no'} -> "
          f"{'stage 1 (delay3 per-interface re-centering, detected interface)' if pay and dok else 'per-interface adaptation CLOSED'}")


if __name__ == "__main__":
    main()
