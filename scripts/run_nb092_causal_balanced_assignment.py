"""NB-092: causal balanced assignment (Sinkhorn fixed point) instead of one-step prior equalisation.

NB-086 subtracts log(3 * running mean of p) once: a single step towards uniform predicted class
frequencies.  Cues are balanced by design (10/10/10 per run), and NB-086's sensitivity grid moved
monotonically with stronger correction (closed-loop gamma 1.5: known +0.043 vs +0.031).  The principled
version is the fixed point: at window t, find the 3-vector bias b such that the softmax of (log p + b)
over the current and earlier windows of the stream, plus n0 uniform pseudo-windows, has uniform mean;
predict argmax(log p_t + b).  One unscaled step b <- b - log(3 * mean(b)) from b = 0 is exactly NB-086
(verified to 2e-16); NB-092 runs a rescaled step (x (n0+t)/t) to convergence, warm-started from the
previous window's b (warm and cold starts agree to 2e-7).  Causal, label-free,
reset per stream, a 3-vector of state; inference-only.

Analysis on the saved NB-083 / NB-065 / NB-072 / NB-079 probabilities (H with AdaBN n0 30), as NB-086.
Reference: NB-087 configuration (NB-086 raw, gamma 1, n0 30).
Primary (pre-declared): Sinkhorn, n0 = 30, temperature 1.
Sensitivity (not promotable): n0 10 / 100.
Diagnostics (not deployable, they use the future or labels): non-causal Sinkhorn over the whole
stream (label-free upper bound for balancing) and the oracle per-cell bias (NB-085).

Gate (paired per unit, pass if either holds):
  A: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
  B: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.
Runs in a few minutes on CPU; writes outputs/NB-092/results_nb092.csv.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-092"
REF = "NB-087 (equalise g1 n30)"
PRIMARY = "sinkhorn_n30"
ITERS, TOL = 50, 1e-6


def softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


def solve_bias(logp, n0, b):
    """Bias b with mean(softmax(logp + b)) over windows plus n0 uniform pseudo-windows = 1/3 each."""
    scale = (n0 + len(logp)) / len(logp)   # the windows carry only t/(n0+t) of the mean; undo that damping
    for _ in range(ITERS):
        m = (n0 / 3.0 + softmax(logp + b).sum(0)) / (n0 + len(logp))
        step = np.log(3.0 * m); b = b - scale * step; b -= b.mean()
        if np.abs(scale * step).max() < TOL:
            break
    return b


def sinkhorn_causal(p, stream, n0):
    out = np.empty_like(p); logp = np.log(np.clip(p, 1e-9, 1.0))
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s); b = np.zeros(3)
        for t in range(len(idx)):
            b = solve_bias(logp[idx[:t + 1]], n0, b)       # current + earlier windows only
            out[idx[t]] = softmax(logp[idx[t]] + b)
    return out


def sinkhorn_whole_stream(p, stream):
    out = np.empty_like(p); logp = np.log(np.clip(p, 1e-9, 1.0))
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s)
        out[idx] = softmax(logp[idx] + solve_bias(logp[idx], 0.0, np.zeros(3)))
    return out


def oracle_bias(p, y, stream, ctx):
    """Best constant 3-vector bias per cell, chosen with labels (grid search; upper bound)."""
    logp = np.log(np.clip(p, 1e-9, 1.0)); pred = np.empty(len(p), int)
    grid = np.linspace(-3, 3, 25)
    for s in np.unique(stream):
        for c in np.unique(ctx[stream == s]):
            m = np.flatnonzero((stream == s) & (ctx == c)); best = (-1, None)
            for b1 in grid:
                for b2 in grid:
                    pr = (logp[m] + np.array([0.0, b1, b2])).argmax(1)
                    acc = np.mean([np.mean(pr[y[m] == k] == k) for k in np.unique(y[m])])
                    if acc > best[0]:
                        best = (acc, pr)
            pred[m] = best[1]
    return pred


def main():
    OUT.mkdir(parents=True, exist_ok=True); rows = []
    for scope, unit, y, st, ctx, run, br in units():
        p = br["H"]; sc = lambda q: cell_mean(y, q.argmax(1), st, ctx)
        add = lambda v, s: rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
        add("H_adabn30 (no equalisation)", sc(p))
        add(REF, sc(equalise(p, st, 1.0, 30, False)))
        for n0 in (10, 30, 100):
            add(f"sinkhorn_n{n0}", sc(sinkhorn_causal(p, st, float(n0))))
        add("diag: sinkhorn whole stream", sc(sinkhorn_whole_stream(p, st)))
        add("diag: oracle per-cell bias", cell_mean(y, oracle_bias(p, y, st, ctx), st, ctx))
        print("done", scope, unit, flush=True)
    r = pd.DataFrame(rows); tmp = OUT / "results_nb092.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb092.csv")
    pd.set_option("display.width", 250); gate = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string())
        summary = []
        for v in t.columns:
            if v == REF: continue
            dd = t[v] - t[REF]
            summary.append(dict(variant=v, mean=t[v].mean(), delta_vs_ref=dd.mean(), se=dd.std(ddof=1) / np.sqrt(len(dd)), up=int((dd > 0).sum()), n=len(dd)))
            if v == PRIMARY: gate[scope] = (dd.mean(), int((dd > 0).sum()), len(dd))
        print(f"reference {REF} mean {t[REF].mean():.4f}")
        print(pd.DataFrame(summary).sort_values("delta_vs_ref", ascending=False).round(4).to_string(index=False))
    if len(gate) == 2:
        lo, kn = gate["loso"], gate["known"]
        a = lo[0] >= 0.02 and lo[1] >= 5 and kn[0] >= -0.01
        b = lo[0] >= -0.01 and kn[0] >= 0.02 and kn[1] >= 3
        print(f"\nGATE ({PRIMARY}): LOSO {lo[0]:+.4f} up {lo[1]}/{lo[2]}, known {kn[0]:+.4f} up {kn[1]}/{kn[2]}"
              f" -> A {'pass' if a else 'fail'}, B {'pass' if b else 'fail'} -> {'PASS' if a or b else 'FAIL'}")


if __name__ == "__main__":
    main()
