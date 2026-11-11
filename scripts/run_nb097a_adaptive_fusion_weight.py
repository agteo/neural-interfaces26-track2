"""NB-097a (analysis only): give the adapted covbal more fusion weight as the stream goes on.

NB-096's adapted covbal gains about +0.05 on its own on unseen subjects, but only about +0.01 inside
the fusion, where it is fixed at 0.40 and the unadapted nets carry 0.50.  Here the covbal weight at
stream position t is a(t) = a0 + (a1 - a0) * min(1, t / T); ms/msa and nets share the rest in their
NB-087 ratio (1 : 5).  Prior equalisation as NB-087.  The weight depends only on t, so it is causal.

Inputs (no refits): saved NB-096 adapted covbal (`cb_bal_W3_s60`, `cb_bal_W10_s60`) and the NB-087
branches (NB-085 `units`).  Control: the same weights with the UNADAPTED covbal, to separate
"adaptation earns more weight" from "covbal deserved more weight anyway".
Variants: fixed a in {0.4, 0.5, 0.6}; ramps 0.4 -> 0.6 and 0.4 -> 0.7 over T = 100 windows.
Reference: NB-087 (unadapted, a = 0.4).  Reports whole-stream deltas with the usual gate arithmetic;
analysis only (choices feed the pre-declared NB-098 stack).  CPU, seconds.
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

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-097a"
SCHEDULES = {"a0.4": (0.4, 0.4), "a0.5": (0.5, 0.5), "a0.6": (0.6, 0.6), "ramp0.4-0.6": (0.4, 0.6), "ramp0.4-0.7": (0.4, 0.7)}
T = 100
COVBALS = ("unadapted", "bal_W3_s60", "bal_W10_s60")


def position(stream):
    pos = np.empty(len(stream), int)
    for s in np.unique(stream):
        i = np.flatnonzero(stream == s); pos[i] = np.arange(len(i))
    return pos


def fuse(cb, ms, nets, st, a0, a1):
    a = (a0 + (a1 - a0) * np.minimum(1.0, position(st) / T))[:, None]
    H = a * cb + (1 - a) * (ms / 6.0 + 5.0 * nets / 6.0)     # NB-087: 0.4 cb + 0.1 ms + 0.5 nets
    return equalise(H, st, 1.0, 30, False)


def main():
    OUT.mkdir(parents=True, exist_ok=True); un = {u[1]: u for u in units()}; rows = []
    for scope, name, *_ in JOBS:
        z = np.load(O / f"NB-096/{name}.npz"); us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        for u in us:
            _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
            assert np.array_equal(z["y"][sl], y)
            ref = equalise(br["H"], st, 1.0, 30, False)
            assert np.allclose(fuse(br["covbal"], br["ms"], br["nets"], st, 0.4, 0.4), ref), "fusion not reproduced"
            rows.append(dict(scope=scope, unit=unit, variant="NB-087", score=cell_mean(y, ref.argmax(1), st, ctx)))
            for c in COVBALS:
                cb = br["covbal"] if c == "unadapted" else z[f"cb_{c}"][sl]
                for sname, (a0, a1) in SCHEDULES.items():
                    if c == "unadapted" and sname == "a0.4": continue
                    q = fuse(cb, br["ms"], br["nets"], st, a0, a1)
                    rows.append(dict(scope=scope, unit=unit, variant=f"{c} {sname}", score=cell_mean(y, q.argmax(1), st, ctx)))
    r = pd.DataFrame(rows); tmp = OUT / "results_nb097a.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb097a.csv")
    summ = []
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        for v in t.columns:
            if v == "NB-087": continue
            dd = t[v] - t["NB-087"]
            summ.append(dict(variant=v, scope=scope, delta=dd.mean(), se=dd.std(ddof=1) / np.sqrt(len(dd)), up=f"{(dd > 0).sum()}/{len(dd)}"))
    s = pd.DataFrame(summ).pivot(index="variant", columns="scope", values=["delta", "se", "up"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s[["delta_loso", "se_loso", "up_loso", "delta_known", "se_known", "up_known"]].sort_values("delta_loso", ascending=False)
    pd.set_option("display.width", 220)
    print("Whole streams, delta vs NB-087:"); print(s.to_string(float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    main()
