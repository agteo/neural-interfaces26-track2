"""NB-124: confirmation of NB-116 / NB-116b at a re-fit of the delay3 head with C 3e-4 (score-only after
the re-fit).  The standard confirmation step (NB-103 used it): a different regularisation of the same
branch, so a gain that only exists at C 1e-3 shows up as fragile.

Re-fit: NB-104's delay3 branch unchanged except LogisticRegression C 3e-4 (run_nb104 load / featurize,
band by band).  Outputs outputs/NB-124/delay3_C3e-4/<unit>.npz.  Then, with the re-fitted probabilities:
  NB-110c  = equalise(0.4 d3c + 0.1 ms + 0.5 nets)
  NB-116c  = urn(NB-110c)
  NB-116bc = urn(equalise(0.4 temper(d3c, Tc) + ...)), Tc fitted by NLL on the 8 LOSO folds' d3c
             (as NB-116b; also the nested per-unit T as NB-115 did).
Pre-declared confirmation (each step must keep its sign at C 3e-4):
  NB-116c vs NB-110c: LOSO >= 0 and known >= 0;   NB-116bc vs NB-116c: LOSO >= 0 and known >= 0.
  NB-110c vs NB-103 is printed for reference.
CPU (4 threads), about 5 GB RAM peak (as NB-104), about 15-20 min.  Resumable, atomic.
"""
import os, sys, time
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
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb104_multilag_delay import load  # noqa: E402
from run_nb115_delay_temperature import fit_T, temper  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-124"; BR = OUT / "delay3_C3e-4"; D2 = O / "NB-102/delay"
C = 3e-4


def run_unit(scope, name, splits, subj, cache, un):
    path = BR / f"{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    t0 = time.time()
    if splits not in cache:
        cache.clear(); cache[splits] = load(splits)
    d, F, logc = cache[splits]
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
    BR.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, p=p, y=yh, stream=d["stream"][held]); os.replace(tmp, path)
    print(f"done {name} C {C:g}: {time.time() - t0:.0f}s", flush=True)


def units_c(un):
    for scope, name, *_ in JOBS:
        z = np.load(BR / f"{name}.npz"); z2 = np.load(D2 / f"{name}.npz")
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        for u in us:
            n = len(u[2]); yield u + (z["p"][off:off + n], z2["p"][off:off + n]); off += n


def main():
    un = {u[1]: u for u in units()}; cache = {}
    for scope, name, splits, subj in JOBS:
        run_unit(scope, name, splits, subj, cache, un)
    cache.clear()
    U = list(units_c(un)); lo = [u for u in U if u[0] == "loso"]
    Tc = fit_T(np.concatenate([u[7] for u in lo]), np.concatenate([u[2] for u in lo]).astype(int))
    Tn = {u[1]: fit_T(np.concatenate([v[7] for v in lo if v[1] != u[1]]), np.concatenate([v[2] for v in lo if v[1] != u[1]]).astype(int)) for u in U}
    print(f"T at C 3e-4: all-LOSO {Tc:.3f}; nested {min(Tn.values()):.2f}-{max(Tn.values()):.2f}")
    rows = []
    for scope, unit, y, st, ctx, run, br, d3c, d2 in U:
        sc = lambda q: cell_mean(y, q.argmax(1), st, ctx); eq = lambda c: equalise(0.4 * c + 0.1 * br["ms"] + 0.5 * br["nets"], st, 1.0, 30, False)
        urn = lambda q: apply(q, st, run, "sched", 1.0)
        V = {"NB-103": sc(eq(d2)), "NB-110c": sc(eq(d3c)), "NB-116c": sc(urn(eq(d3c))),
             "NB-116bc (all-LOSO T)": sc(urn(eq(temper(d3c, Tc)))), "NB-116bc (nested T)": sc(urn(eq(temper(d3c, Tn[unit]))))}
        for v, s in V.items():
            rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 250); res = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.round(4).to_string())
        for a, b in (("NB-110c", "NB-103"), ("NB-116c", "NB-110c"), ("NB-116bc (all-LOSO T)", "NB-116c"), ("NB-116bc (nested T)", "NB-116c")):
            dd = t[a] - t[b]; res[(scope, a)] = dd.mean()
            print(f"  {a:22s} vs {b:8s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {int((dd > 1e-12).sum())}/{len(dd)} down {int((dd < -1e-12).sum())}")
    ok16 = res[("loso", "NB-116c")] >= 0 and res[("known", "NB-116c")] >= 0
    ok16b = res[("loso", "NB-116bc (all-LOSO T)")] >= 0 and res[("known", "NB-116bc (all-LOSO T)")] >= 0
    print(f"\nCONFIRM urn (NB-116 step): {'holds' if ok16 else 'does NOT hold'}; temperature (NB-116b step): {'holds' if ok16b else 'does NOT hold'}")


if __name__ == "__main__":
    main()
