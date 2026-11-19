"""NB-131 stage 0: what do the subject-invariance steps cost the KNOWN participants? (score-only)

Hypothesis (research 2026-11-19): the top-10 cluster at 0.834-0.859 likely wins on the known-participant cells
(later sessions of all ten public participants, about half the sealed set).  Our stack is built for unseen
subjects: causal Euclidean alignment ("a" families), causal AdaBN, per-session re-centering, subject-balanced
weights.  If invariance caps known-participant accuracy, a less invariant net mix should score higher on the
known units (P04/P10 s2/s3, trained with their s1) while losing on LOSO.

Variants of the NET half of the fusion (everything else as NB-116: urn(equalise(0.4 d3 + 0.1 ms + 0.5 N))):
  N = all6 AdaBN30 (NB-116) | all6 no AdaBN | raw3 (sh, shB, fb) AdaBN30 | raw3 no AdaBN | aligned3 AdaBN30 |
      aligned3 no AdaBN | all6 AdaBN100 (slower adaptation)
Each also scored for nets alone.
Pre-declared reading: "invariance costs known" if any less-invariant N beats NB-116 on known by >= +0.02 with
>= 3/4 up; then stage 1 builds a known-oriented model.  Otherwise the nets' invariance is not the cap.
CPU, < 1 GB, seconds.  Writes outputs/NB-131/stage0.csv atomically.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb085_cell_diagnostic import HELD, O, m3  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb112_urn_on_delay3 import units_d3  # noqa: E402

OUT = O / "NB-131"
RAW, ALI = ("sh", "shB", "fb"), ("sha", "shBa", "fba")
VAR = {"all6 adabn30 (NB-116)": (RAW + ALI, "_adabn30"), "all6 no adabn": (RAW + ALI, ""), "all6 adabn100": (RAW + ALI, "_adabn100"),
       "raw3 adabn30": (RAW, "_adabn30"), "raw3 no adabn": (RAW, ""), "aligned3 adabn30": (ALI, "_adabn30"), "aligned3 no adabn": (ALI, "")}


def nets_for(unit):
    if unit.startswith("S"):
        z = np.load(O / f"NB-083/probs_subject_{unit[1:]}.npz"); m = slice(None)
    else:
        z = np.load(O / "NB-083/probs_known.npz"); s = [k for k, v in HELD.items() if v == unit][0]; m = z["stream"] == s
    return {v: np.mean([m3(z, f, suf)[m] for f in fams], 0) for v, (fams, suf) in VAR.items()}


def main():
    rows = []
    for scope, unit, y, st, ctx, run, br, d3 in units_d3():
        N = nets_for(unit); assert np.allclose(N["all6 adabn30 (NB-116)"], br["nets"]), f"{unit}: nets mismatch"
        for v, n in N.items():
            fused = apply(equalise(0.4 * d3 + 0.1 * br["ms"] + 0.5 * n, st, 1.0, 30, False), st, run, "sched", 1.0)
            rows.append(dict(scope=scope, unit=unit, variant=v, fusion=cell_mean(y, fused.argmax(1), st, ctx), alone=cell_mean(y, n.argmax(1), st, ctx)))
    r = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "stage0.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "stage0.csv")
    pd.set_option("display.width", 220); hit = []
    for col in ("fusion", "alone"):
        for scope in ("loso", "known"):
            t = r[r.scope == scope].pivot(index="unit", columns="variant", values=col); ref = t["all6 adabn30 (NB-116)"]
            print(f"\n== {col}, {scope} =="); print(t.round(4).to_string())
            for v in VAR:
                if v.startswith("all6 adabn30"): continue
                dd = t[v] - ref; up = int((dd > 1e-12).sum())
                print(f"  {v:20s} vs NB-116 nets {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
                if col == "fusion" and scope == "known" and dd.mean() >= 0.02 and up >= 3: hit.append(v)
    print(f"\nSTAGE 0: {'invariance costs known -> stage 1 (' + ', '.join(hit) + ')' if hit else 'nets invariance is NOT the known-cell cap'}")


if __name__ == "__main__":
    main()
