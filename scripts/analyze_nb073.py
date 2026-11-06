import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
O = {n: ROOT / f"tracks/bci_decoding/outputs/NB-{n}" for n in ("065", "067", "070", "072", "073")}
m = lambda zz, k: np.mean([zz[f"{k}{i}"] for i in range(3)], 0)


def blends(cb, ms, sh, shB, fb, msa, sha, shBa, fba):
    bp6 = (sh + sha + shB + shBa + fb + fba) / 6
    return {"NB-067 (unaligned)": .4*cb+.1*ms+.5*(sh+shB+fb)/3,
            "all aligned": .4*cb+.1*msa+.5*(sha+shBa+fba)/3,
            "HYBRID H": .4*cb+.1*(ms+msa)/2+.5*bp6,
            "H, bp-only": .4*cb+.6*bp6,
            "H, no ms": .4*cb+.6*bp6, 
            "H, cov .3": .3*cb+.1*(ms+msa)/2+.6*bp6,
            "H, cov .5": .5*cb+.5*bp6}


rows = []
for f in sorted(glob.glob(str(O["072"] / "probs_subject_*.npz"))):
    h = int(Path(f).stem.split("_")[-1])
    w, z, a, b = (np.load(O[n] / f"probs_subject_{h}.npz") for n in ("065", "067", "070", "072"))
    V = blends(w["covbal"], m(w, "ms"), m(w, "sh"), m(z, "shB"), m(z, "fb"), m(b, "msa"), m(a, "sha"), m(b, "shBa"), m(b, "fba"))
    for k, p in V.items():
        rows.append(dict(variant=k, h=h, s=cell_mean(w["y"], p.argmax(1), w["stream"], w["context"])))
r = pd.DataFrame(rows).pivot(index="h", columns="variant", values="s"); n = len(r)
print("LOSO"); print(r.mean().round(4).to_string())
for k in r.columns:
    dd = r[k] - r["NB-067 (unaligned)"]
    print(f"  {k:22s} vs NB-067 {dd.mean():+.4f} (SE {dd.std(ddof=1)/np.sqrt(n):.4f}) up {(dd>0).sum()}/{n}")
print("\nP10")
p = []
for s in (2, 3):
    f = O["073"] / f"p10_session_{s}.npz"
    if not f.exists(): continue
    z = np.load(f)
    V = blends(z["covbal"], m(z, "ms"), m(z, "sh"), m(z, "shB"), m(z, "fb"), m(z, "msa"), m(z, "sha"), m(z, "shBa"), m(z, "fba"))
    for k, q in V.items():
        p.append(dict(variant=k, s=s, v=cell_mean(z["y"], q.argmax(1), z["stream"], z["context"])))
if p:
    t = pd.DataFrame(p).pivot(index="variant", columns="s", values="v")
    t["d2_vs_067"] = t[2] - t.loc["NB-067 (unaligned)", 2]; t["d3_vs_067"] = t[3] - t.loc["NB-067 (unaligned)", 3]
    print(t.round(4).to_string())
