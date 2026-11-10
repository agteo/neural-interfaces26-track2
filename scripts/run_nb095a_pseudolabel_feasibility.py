"""NB-095a (analysis only): pseudo-label feasibility checks on saved outputs (analysis only).
1. Accuracy of confident NB-087 predictions (by stream-quantile of max prob).
2. Class-centre adaptation in centred-log-prob space: label oracle (causal, past true labels)
   vs pseudo-label (past confident predictions), prototypes shrunk to leave-unit-out priors."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean
from run_nb085_cell_diagnostic import units
from run_nb086_causal_prior_equalisation import equalise

U = []
for scope, unit, y, st, ctx, run, br in units():
    q = equalise(br["H"], st, 1.0, 30, False)
    f = np.log(np.clip(q, 1e-9, 1)); f -= f.mean(1, keepdims=True)
    U.append(dict(scope=scope, unit=unit, y=y, st=st, ctx=ctx, q=q, f=f))

rows = []
for u in U:
    conf = u["q"].max(1); pred = u["q"].argmax(1); r = dict(scope=u["scope"], unit=u["unit"], acc_all=np.mean(pred == u["y"]))
    for frac in (0.1, 0.3, 0.5):
        m = np.zeros(len(conf), bool)
        for s in np.unique(u["st"]):
            i = np.flatnonzero(u["st"] == s); m[i] = conf[i] >= np.quantile(conf[i], 1 - frac)
        r[f"acc_top{int(frac*100)}"] = np.mean(pred[m] == u["y"][m])
    # causal threshold variant: confident if conf >= running 70th pct of past conf
    rows.append(r)
c1 = pd.DataFrame(rows)
print("== Check 1: accuracy of confident predictions (NB-087 output) ==")
print(c1.round(3).to_string(index=False)); print(c1.groupby("scope").mean(numeric_only=True).round(3))

def prior_protos(k):
    others = [u for j, u in enumerate(U) if j != k and u["scope"] == U[k]["scope"]] or [u for j, u in enumerate(U) if j != k]
    F = np.concatenate([o["f"] for o in others]); Y = np.concatenate([o["y"] for o in others])
    return np.stack([F[Y == c].mean(0) for c in range(3)])

def adapt(u, P0, mode, n0, frac=0.3):
    f, y, st = u["f"], u["y"], u["st"]; conf = u["q"].max(1); pred = u["q"].argmax(1); out = pred.copy()
    for s in np.unique(st):
        idx = np.flatnonzero(st == s); S = np.zeros((3, 3)); N = np.zeros(3); past_conf = []
        for t, i in enumerate(idx):
            mu = (n0 * P0 + S) / (n0 + N)[:, None]
            out[i] = np.argmin(((f[i] - mu) ** 2).sum(1))
            if mode == "oracle":
                S[y[i]] += f[i]; N[y[i]] += 1
            else:
                past_conf.append(conf[i])
                if t >= 10 and conf[i] >= np.quantile(past_conf, 1 - frac):
                    S[pred[i]] += f[i]; N[pred[i]] += 1
    return out

rows = []
for k, u in enumerate(U):
    P0 = prior_protos(k); sc = lambda p: cell_mean(u["y"], p, u["st"], u["ctx"])
    r = dict(scope=u["scope"], unit=u["unit"], ref=sc(u["q"].argmax(1)), protos_static=adapt(u, P0, "oracle", 1e12) )
    r["protos_static"] = sc(r["protos_static"])
    for n0 in (10, 30):
        r[f"oracle_n{n0}"] = sc(adapt(u, P0, "oracle", n0))
        for frac in (0.3, 0.5):
            r[f"pseudo_n{n0}_top{int(frac*100)}"] = sc(adapt(u, P0, "pseudo", n0, frac))
    rows.append(r)
c2 = pd.DataFrame(rows)
print("\n== Check 2: class-centre adaptation (centred log-prob space), score ==")
print(c2.round(4).to_string(index=False))
for scope, g in c2.groupby("scope"):
    print(f"\n{scope}: delta vs ref (mean, up/n)")
    for col in c2.columns[3:]:
        d = g[col] - g["ref"]; print(f"  {col:22s} {d.mean():+.4f}  {(d > 0).sum()}/{len(d)}")
