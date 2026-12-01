"""NB-145: self-gated order filter (review idea C, 2026-11-20).  Score-only, saved member probabilities.

Basis: the sealed order is no longer chronological and its new structure is private (NB-141).  If the hidden
order happened to be class-structured (blocks, sorting), the model's own consecutive predictions would agree far
more (or less) often than chance; under an exchangeable shuffle they agree at about sum_k f_k^2 (f = predicted
class frequencies).  Expected under structure: rare (review estimate: ~5 %), so the filter must be a no-op otherwise.

Filter (causal, label-free, per stream; state resets per stream):
  base q_t = NB-110 output (equalise(0.4 d3 + 0.1 ms + 0.5 nets), gamma 1, n0 30) in stream order.
  Gate: after >= 60 windows, excess = agree_rate - sum_k f_k^2 of argmax predictions so far; fire (latched) if
        excess > +0.20 or < -0.15.  Before firing the output is exactly q_t.
  After firing: forward filter with a transition matrix estimated online from consecutive filtered posteriors
        (counts + 1 per cell): out_t ∝ (out_{t-1} T) * q_t.
Stage 0 checks (pre-declared):
  1. no-op: fire rate on dev streams, chronological and 3 within-stream shuffles, must be 0 (else redesign);
  2. recovery: on a synthetic class-blocked order (true-label blocks of 6 and 12 windows, block order random;
     labels used only to build the ORDER, never by the filter) the gate fires and the filter gains >= +0.05.
  If both hold, the filter is a zero-cost insurance layer; shipping it is my call (it targets the
  evaluation order, not the EEG).  CPU, seconds.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN  # noqa: E402
from run_nb141_shuffled_stream_rescore import order  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-145"; D3 = O / "NB-104/delay3"
MIN_N, HI, LO = 60, 0.20, -0.15


def gated_filter(q):
    out = q.copy(); C = np.ones((3, 3)); cnt = np.zeros(3); agree = 0; fired = False; fire_t = -1; prev = None
    for t in range(len(q)):
        pred = int(q[t].argmax()); cnt[pred] += 1
        if t > 0:
            agree += int(pred == int(q[t - 1].argmax()))
        if fired:
            T = C / C.sum(1, keepdims=True); post = (prev @ T) * q[t]; out[t] = post / post.sum()
        if prev is not None:
            C += np.outer(prev, out[t])
        prev = out[t]
        if not fired and t + 1 >= MIN_N:
            excess = agree / t - np.sum((cnt / (t + 1)) ** 2)
            if excess > HI or excess < LO:
                fired, fire_t = True, t
    return out, fired, fire_t


def block_order(y, stream, B, seed):
    """Synthetic class-structured order: per stream, same-class blocks of B windows in random block order."""
    rng = np.random.default_rng(seed); o = np.arange(len(y))
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s); blocks = []
        for k in range(3):
            ik = rng.permutation(idx[y[idx] == k]); blocks += [ik[a:a + B] for a in range(0, len(ik), B)]
        o[idx] = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
    return o


def main():
    OUT.mkdir(parents=True, exist_ok=True); un = {u[1]: u for u in units()}; rows = []
    for scope, name, *_ in JOBS:
        z3 = np.load(D3 / f"{name}.npz")["p"]; us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        for _, unit, y, st, ctx, run, br in us:
            n = len(y); sl = slice(off, off + n); off += n; raw0 = 0.4 * z3[sl] + 0.1 * br["ms"] + 0.5 * br["nets"]
            orders = {"chrono": order(st, None), **{f"shuffle{s}": order(st, s) for s in (0, 1, 2)},
                      "blocks6": block_order(y, st, 6, 0), "blocks12": block_order(y, st, 12, 0)}
            for oname, o in orders.items():
                ys, sts, ctxs = y[o], st[o], ctx[o]; base = equalise(raw0[o], sts, 1.0, 30, False)
                filt = np.empty_like(base); fired = []
                for s in np.unique(sts):
                    i = np.flatnonzero(sts == s); filt[i], f, ft = gated_filter(base[i]); fired.append((f, ft))
                sc = lambda p: cell_mean(ys, p.argmax(1), sts, ctxs)
                rows.append(dict(scope=scope, unit=unit, order=oname, base=sc(base), filtered=sc(filt),
                                 fired=sum(f for f, _ in fired), streams=len(fired),
                                 fire_t=min([t for f, t in fired if f], default=-1)))
    r = pd.DataFrame(rows); r["delta"] = r.filtered - r.base
    tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 200)
    s = r.groupby(["order", "scope"]).agg(base=("base", "mean"), filtered=("filtered", "mean"), delta=("delta", "mean"),
                                          units_up=("delta", lambda d: int((d > 1e-12).sum())), fired=("fired", "sum"),
                                          streams=("streams", "sum"), first_fire=("fire_t", lambda t: t[t >= 0].min() if (t >= 0).any() else -1))
    print(s.round(4).to_string())
    real = r[~r.order.str.startswith("blocks")]; syn = r[r.order.str.startswith("blocks")]
    noop = real.fired.sum() == 0 and np.allclose(real.delta, 0)
    rec = syn.groupby("order").delta.mean().min()
    print(f"\nCHECK 1 no-op on real orders: {'pass' if noop else 'FAIL'} (fired {int(real.fired.sum())} of {int(real.streams.sum())} streams)")
    print(f"CHECK 2 recovery on synthetic blocks: {'pass' if rec >= 0.05 and syn.fired.sum() == syn.streams.sum() else 'FAIL'} "
          f"(min mean gain {rec:+.4f}; fired {int(syn.fired.sum())} of {int(syn.streams.sum())} streams)")


if __name__ == "__main__":
    main()
