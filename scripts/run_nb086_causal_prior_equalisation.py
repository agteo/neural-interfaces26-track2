"""NB-086: label-free causal class-prior equalisation on top of hybrid H + causal AdaBN.

Cues are balanced by design, so within a stream the running mean of the fused class probabilities
should be near uniform.  Per stream (reset at every stream), keep a running mean of the fused
probabilities with a uniform prior of weight n0 and subtract gamma * log(3 * mean) from the
log-probabilities of the current window (current-plus-past, causal, no labels, no metadata).

Two estimators:
  raw  -- running mean of the *unadjusted* probabilities (open loop);
  fb   -- running mean of the *adjusted* probabilities (closed loop; the bias is a 3-vector, so
          the feedback has almost no capacity to learn label noise, unlike NB-078).

Analysis only on the saved NB-083 / NB-065 / NB-072 / NB-079 probabilities (as NB-085).
Primary variant (pre-declared): raw, gamma = 1.0, n0 = 30.  Others are sensitivity.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-086"
GAMMAS = (0.5, 1.0, 1.5)
PRIORS = (10, 30, 100)
PRIMARY = ("raw", 1.0, 30)


def equalise(p, stream, gamma, n0, feedback):
    """Causal prior equalisation of probabilities p (acquisition order within each stream)."""
    out = np.empty_like(p); logp = np.log(np.clip(p, 1e-9, 1.0))
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s); acc = np.full(3, n0 / 3.0)
        for t, i in enumerate(idx, start=1):
            if feedback:
                mean = acc / (n0 + t - 1)                      # past adjusted windows + prior
                z = logp[i] - gamma * np.log(3.0 * mean)
                q = np.exp(z - z.max()); q /= q.sum(); acc += q
            else:
                acc += p[i]; mean = acc / (n0 + t)             # current + past raw windows + prior
                z = logp[i] - gamma * np.log(3.0 * mean)
                q = np.exp(z - z.max()); q /= q.sum()
            out[i] = q
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True); rows = []
    for scope, unit, y, st, ctx, run, br in units():
        p = br["H"]; sc = lambda q: cell_mean(y, q.argmax(1), st, ctx)
        rows.append(dict(scope=scope, unit=unit, variant="H_adabn30", score=sc(p)))
        for est in ("raw", "fb"):
            for g in GAMMAS:
                for n0 in PRIORS:
                    rows.append(dict(scope=scope, unit=unit, variant=f"{est}_g{g:g}_n{n0}",
                                     score=sc(equalise(p, st, g, n0, est == "fb"))))
        print("done", scope, unit, flush=True)
    r = pd.DataFrame(rows); tmp = OUT / "results_nb086.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb086.csv")
    pd.set_option("display.width", 250); gate = {}
    prim = f"{PRIMARY[0]}_g{PRIMARY[1]:g}_n{PRIMARY[2]}"
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        print(f"\n== {scope} (n = {len(t)}) ==")
        summary = []
        for v in t.columns:
            if v == "H_adabn30": continue
            dd = t[v] - t["H_adabn30"]
            summary.append(dict(variant=v, mean=t[v].mean(), delta=dd.mean(), se=dd.std(ddof=1) / np.sqrt(len(dd)), up=int((dd > 0).sum()), n=len(dd)))
            if v == prim: gate[scope] = (dd.mean(), int((dd > 0).sum()))
        print(f"reference H_adabn30 mean {t['H_adabn30'].mean():.4f}")
        print(pd.DataFrame(summary).sort_values("delta", ascending=False).round(4).to_string(index=False))
        if scope == "known":
            print("\nper session, primary variant:"); print((t[[prim, "H_adabn30"]]).round(4).to_string())
    if len(gate) == 2:
        ok = gate["loso"][0] >= -0.01 and gate["known"][0] >= 0.02 and gate["known"][1] >= 3
        print(f"\nGATE ({prim}): LOSO {gate['loso'][0]:+.4f} (>= -0.01), known {gate['known'][0]:+.4f} up {gate['known'][1]}/4 (>= +0.02, >= 3/4) -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
