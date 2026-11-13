"""NB-103: replace covbal by the NB-102 time-delay covariance branch inside the NB-087 fusion.

NB-102 showed the delay branch beats covbal alone (LOSO 0.581 vs 0.551, 6/8; known 0.620 vs 0.565, 4/4)
but adding it at weight 0.1 gained little.  NB-103 tests the swap, with the weights unchanged:

  PRIMARY  swap      equalise(0.4 delay + 0.1 ms + 0.5 nets)      (gamma 1, n0 30, raw), delay = NB-102 C 1e-3
  CONFIRM  swap_C    the same with the delay branch re-fitted at C = 3e-4 (pre-declared)
  sensitivity (not promotable): NB-102 0.2 cb + 0.2 delay; branch alone vs covbal alone.

This hypothesis was chosen after seeing the NB-102 units, so a pass is weak evidence.  Decision rule
(pre-declared): PASS only if the primary meets the gate AND the confirmation meets the gate.  A pass goes
to the user for a decision; packaging is a separate step.
Gate (paired per unit vs NB-087; pass if either): A LOSO >= +0.02 with >= 5/8 up and known >= -0.01;
                                                  B LOSO >= -0.01 and known >= +0.02 with >= 3/4 up.

Part 1 (default, seconds): scores from the saved NB-102 outputs (and the re-fit, once present).
Part 2 (--refit, about 1-1.5 h CPU, about 4.5 GB RAM): re-fits the delay branch at C 3e-4 into
outputs/NB-103/delay_C3e-4/<unit>.npz with NB-102's run_unit (resumable, atomic), then scores.
"""
import argparse, os, sys
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-103"
DELAY = O / "NB-102/delay"
C_CONFIRM = 3e-4
REFIT = OUT / "delay_C3e-4"
N0 = 30
REF, PRIMARY, CONFIRM = "NB-087", "swap (primary)", "swap, C 3e-4 (confirmation)"


def refit(un):
    from run_nb102_delay_covariance import run_unit  # heavy imports only when fitting
    REFIT.mkdir(parents=True, exist_ok=True); cache = {}
    for scope, name, splits, subj in JOBS:
        run_unit("delay", scope, name, splits, subj, cache, un, REFIT, C=C_CONFIRM)


def score(un):
    rows = []
    for scope, name, *_ in JOBS:
        z = np.load(DELAY / f"{name}.npz"); rp = REFIT / f"{name}.npz"; zr = np.load(rp) if rp.exists() else None
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        yy = np.concatenate([u[2] for u in us])
        assert np.array_equal(z["y"], yy) and (zr is None or np.array_equal(zr["y"], yy)), f"{name}: order mismatch"
        for u in us:
            _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
            cb, ms, nets, dl = br["covbal"], br["ms"], br["nets"], z["p"][sl]
            fuse = lambda q: equalise(q, st, 1.0, N0, False); sc = lambda q: cell_mean(y, q.argmax(1), st, ctx)
            ref = fuse(0.4 * cb + 0.1 * ms + 0.5 * nets); assert np.allclose(ref, fuse(br["H"]))
            V = {REF: sc(ref), PRIMARY: sc(fuse(0.4 * dl + 0.1 * ms + 0.5 * nets)),
                 "NB-102 0.2cb+0.2delay": sc(fuse(0.2 * cb + 0.2 * dl + 0.1 * ms + 0.5 * nets)),
                 "covbal alone": sc(cb), "delay alone": sc(dl)}
            if zr is not None:
                dr = zr["p"][sl]
                V[CONFIRM] = sc(fuse(0.4 * dr + 0.1 * ms + 0.5 * nets)); V["delay alone, C 3e-4"] = sc(dr)
            for v, s in V.items():
                rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "results_nb103.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb103.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string())
        for v in t.columns:
            if v == REF or "alone" in v: continue
            dd = t[v] - t[REF]; g.setdefault(v, {})[scope] = (dd.mean(), int((dd > 1e-12).sum()), len(dd))
            print(f"  {v:32s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {(dd > 1e-12).sum()}/{len(dd)}")
        for a, b in (("delay alone", "covbal alone"), ("delay alone, C 3e-4", "covbal alone")):
            if a in t:
                dd = t[a] - t[b]; print(f"  {a} {t[a].mean():.4f} vs {b} {t[b].mean():.4f} ({dd.mean():+.4f}, up {(dd > 0).sum()}/{len(dd)})")
    ok = {}
    for v in (PRIMARY, CONFIRM, "NB-102 0.2cb+0.2delay"):
        if v in g and len(g[v]) == 2:
            line = gate_line(f"{'GATE' if v in (PRIMARY, CONFIRM) else 'sensitivity'} [{v}]", g[v]["loso"], g[v]["known"])
            print(line); ok[v] = line.endswith("PASS")
    if CONFIRM not in ok:
        print(f"\nDECISION: incomplete - primary {'passes' if ok.get(PRIMARY) else 'fails'}; run --refit for the confirmation"
              + ("" if ok.get(PRIMARY) else " (not needed: the primary already fails, so NB-103 fails)"))
    else:
        print(f"\nDECISION (primary AND confirmation must pass): {'PASS -> user decision' if ok[PRIMARY] and ok[CONFIRM] else 'FAIL'}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--refit", action="store_true"); a = ap.parse_args()
    un = {u[1]: u for u in units()}
    if a.refit:
        refit(un)
    score(un)


if __name__ == "__main__":
    main()
