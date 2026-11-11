"""NB-098a (analysis only): score the stacked candidate from saved outputs.

Stack = NB-087 configuration with (i) the 36-net average (NB-083 + NB-093 nets, AdaBN n0 30; NB-094)
and (ii) the causally adapted covbal of NB-096 `bal_W3_s60` (class-balanced pseudo-label refit from
window 60, W 3).  Fusion 0.4 covbal + 0.1 ms/msa + 0.5 nets, prior equalisation gamma 1, n0 30.
Components are shown separately.  Reference: NB-087.  Usual gate arithmetic (both parts were
selected on these units, so a pass is weak evidence).  CPU, seconds.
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
OUT = O / "NB-098a"
FAMS = ("sh", "sha", "shB", "shBa", "fb", "fba")
m3 = lambda z, k: np.mean([z[f"{k}{i}_adabn30"] for i in range(3)], 0)


def main():
    OUT.mkdir(parents=True, exist_ok=True); un = {u[1]: u for u in units()}; rows = []
    for scope, name, *_ in JOBS:
        z96 = np.load(O / f"NB-096/{name}.npz")
        f = "probs_known.npz" if scope == "known" else f"probs_subject_{name[1:]}.npz"
        z93 = np.load(O / "NB-093" / f)
        n93 = np.mean([m3(z93, fam) for fam in FAMS], 0)
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        for u in us:
            _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
            assert np.array_equal(z96["y"][sl], y) and np.array_equal(z93["y"][sl], y)
            nets36 = (br["nets"] + n93[sl]) / 2; cb = z96["cb_bal_W3_s60"][sl]
            fuse = lambda c, n: equalise(0.4 * c + 0.1 * br["ms"] + 0.5 * n, st, 1.0, 30, False)
            assert np.allclose(fuse(br["covbal"], br["nets"]), equalise(br["H"], st, 1.0, 30, False))
            for v, q in (("NB-087", fuse(br["covbal"], br["nets"])), ("36 nets only (NB-094)", fuse(br["covbal"], nets36)),
                         ("adapted covbal only (NB-096 bal_W3)", fuse(cb, br["nets"])), ("NB-098 stack", fuse(cb, nets36))):
                rows.append(dict(scope=scope, unit=unit, variant=v, score=cell_mean(y, q.argmax(1), st, ctx)))
    r = pd.DataFrame(rows); tmp = OUT / "results_nb098a.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb098a.csv")
    pd.set_option("display.width", 200); gate = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string())
        for v in t.columns:
            if v == "NB-087": continue
            dd = t[v] - t["NB-087"]
            print(f"  {v:36s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {(dd > 0).sum()}/{len(dd)}")
            if v == "NB-098 stack": gate[scope] = (dd.mean(), int((dd > 0).sum()), len(dd))
    lo, kn = gate["loso"], gate["known"]
    a = lo[0] >= 0.02 and lo[1] >= 5 and kn[0] >= -0.01
    b = lo[0] >= -0.01 and kn[0] >= 0.02 and kn[1] >= 3
    print(f"\nGATE (NB-098 stack): LOSO {lo[0]:+.4f} up {lo[1]}/{lo[2]}, known {kn[0]:+.4f} up {kn[1]}/{kn[2]}"
          f" -> A {'pass' if a else 'fail'}, B {'pass' if b else 'fail'} -> {'PASS' if a or b else 'FAIL'}")


if __name__ == "__main__":
    main()
