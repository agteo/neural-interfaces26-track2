"""NB-096a (analysis only): why does NB-095's causal pseudo-label covbal refit hurt known sessions?
Re-uses saved outputs/NB-095 (no refits). Per stream: accuracy and class balance of the selected
pseudo-labels (selection recomputed exactly as NB-095 from the unadapted NB-087 output), gain over
NB-087 by stream quintile, and covbal-alone change."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN, OUT  # noqa: E402

V = ("W3_top50", "W10_top50")
un = {u[1]: u for u in units()}; rows, quint = [], []
for scope, name, *_ in JOBS:
    z = np.load(OUT / f"{name}.npz"); us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
    for u in us:
        _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
        q87 = z["q87"][sl]
        for s in np.unique(st):
            i = np.flatnonzero(st == s); n = len(i); conf = q87[i].max(1); pl = q87[i].argmax(1)
            sel = np.array([conf[t] >= np.quantile(conf[:t + 1], 0.5) for t in range(n)])
            yy = y[i]; half = np.arange(n) >= n // 2
            r = dict(scope=scope, unit=unit, stream=int(s), n=n, acc87=np.mean(pl == yy),
                     pl_acc=np.mean(pl[sel] == yy[sel]), pl_acc_first=np.mean(pl[sel & ~half] == yy[sel & ~half]),
                     pl_maxclass=np.bincount(pl[sel], minlength=3).max() / sel.sum(),
                     cb_acc0=np.mean(br["covbal"][i].argmax(1) == yy))
            for v in V:
                qa = z[f"q_{v}"][sl][i]; cba = z[f"cb_{v}"][sl][i]
                r[f"d_{v}"] = cell_mean(yy, qa.argmax(1), st[i], ctx[i]) - cell_mean(yy, pl, st[i], ctx[i])
                r[f"cb_d_{v}"] = np.mean(cba.argmax(1) == yy) - r["cb_acc0"]
                flip = qa.argmax(1) != pl
                r[f"flips_{v}"] = flip.mean(); r[f"flip_gain_{v}"] = (np.sum(qa.argmax(1)[flip] == yy[flip]) - np.sum(pl[flip] == yy[flip])) / n
            rows.append(r)
            for k, b in enumerate(np.array_split(np.arange(n), 5)):
                qa = z["q_W3_top50"][sl][i]
                quint.append(dict(scope=scope, quintile=k + 1, d_acc=np.mean(qa[b].argmax(1) == yy[b]) - np.mean(pl[b] == yy[b])))
r = pd.DataFrame(rows); pd.set_option("display.width", 250)
print(r.round(3).to_string(index=False))
print("\nmean by scope:"); print(r.groupby("scope").mean(numeric_only=True).round(3).T.to_string())
for v in V:
    print(f"\ncorr across streams of pseudo-label accuracy with fused gain {v}: {np.corrcoef(r.pl_acc, r[f'd_{v}'])[0, 1]:+.2f};"
          f" with covbal-alone gain: {np.corrcoef(r.pl_acc, r[f'cb_d_{v}'])[0, 1]:+.2f}")
print("\nW3_top50 accuracy gain by stream quintile:"); print(pd.DataFrame(quint).groupby(["scope", "quintile"]).d_acc.mean().unstack().round(3).to_string())
