import sys; sys.path.insert(0, "scripts")
import numpy as np, run_nb145_self_gated_order_filter as m
from run_nb085_cell_diagnostic import units
from run_nb086_causal_prior_equalisation import equalise
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN
from run_nb141_shuffled_stream_rescore import order
from run_nb040_robust_session_reference_cv import cell_mean
un = {u[1]: u for u in units()}

def excess_path(q, start=30):
    p = q.argmax(1); out = []
    for t in range(start, len(q)):
        a = np.mean(p[1:t + 1] == p[:t]); f = np.bincount(p[:t + 1], minlength=3) / (t + 1); out.append(a - np.sum(f ** 2))
    return np.array(out)

def filt_v2(q, min_n, hi, lo, sharp):
    out = q.copy(); p = q.argmax(1); C = np.ones((3, 3)); fired = False
    for t in range(len(q)):
        if fired:
            T = C / C.sum(1, keepdims=True); post = (out[t - 1] @ T) ** sharp * q[t]; out[t] = post / post.sum()
        if t > 0: C[p[t - 1], p[t]] += 1                       # hard transitions of base predictions
        if not fired and t + 1 >= min_n:
            ex = np.mean(p[1:t + 1] == p[:t]) - np.sum((np.bincount(p[:t + 1], minlength=3) / (t + 1)) ** 2)
            fired = ex > hi or ex < lo
    return out, fired

rows = {}
for scope, name, *_ in JOBS:
    z3 = np.load(f"tracks/bci_decoding/outputs/NB-104/delay3/{name}.npz")["p"]; us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
    for _, unit, y, st, ctx, run, br in us:
        n = len(y); sl = slice(off, off + n); off += n; raw0 = 0.4 * z3[sl] + 0.1 * br["ms"] + 0.5 * br["nets"]
        ords = {"chrono": order(st, None), **{f"shuffle{s}": order(st, s) for s in range(10)},
                "blocks6": m.block_order(y, st, 6, 0), "blocks12": m.block_order(y, st, 12, 0)}
        for on, o in ords.items():
            ys, sts, ctxs = y[o], st[o], ctx[o]; base = equalise(raw0[o], sts, 1.0, 30, False)
            for s in np.unique(sts):
                i = np.flatnonzero(sts == s); ex = excess_path(base[i])
                rows.setdefault(on, {"ex": [], "fired": 0, "n": 0, "d": []})
                rows[on]["ex"].append(np.abs(ex).max())
            f2 = np.empty_like(base); fired = 0
            for s in np.unique(sts):
                i = np.flatnonzero(sts == s); f2[i], f = filt_v2(base[i], 30, 0.10, -0.10, 1.0); fired += f
            rows[on]["fired"] += fired; rows[on]["n"] += len(np.unique(sts))
            rows[on]["d"].append(cell_mean(ys, f2.argmax(1), sts, ctxs) - cell_mean(ys, base.argmax(1), sts, ctxs))
for on, v in rows.items():
    print(f"{on:10s} max|excess| over streams {np.max(v['ex']):.3f} (median {np.median(v['ex']):.3f}) | v2 fired {v['fired']}/{v['n']} | v2 mean gain {np.mean(v['d']):+.4f}")
