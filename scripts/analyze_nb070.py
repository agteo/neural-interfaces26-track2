import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
O = {n: ROOT / f"tracks/bci_decoding/outputs/NB-{n}" for n in ("065", "067", "070")}
rows = []
for f in sorted(glob.glob(str(O["070"] / "probs_subject_*.npz"))):
    h = int(Path(f).stem.split("_")[-1]); a, w, z = np.load(f), np.load(O["065"] / f"probs_subject_{h}.npz"), np.load(O["067"] / f"probs_subject_{h}.npz")
    m = lambda zz, k: np.mean([zz[f"{k}{i}"] for i in range(3)], 0)
    sha, sh, shB, fb, ms, cb = m(a, "sha"), m(w, "sh"), m(z, "shB"), m(z, "fb"), m(w, "ms"), w["covbal"]
    V = {"sh_ens (unaligned)": sh, "sh_aligned_ens": sha,
         "NB-067 primary": .4*cb+.1*ms+.5*(sh+shB+fb)/3,
         "NB-067 w/ aligned sh": .4*cb+.1*ms+.5*(sha+shB+fb)/3,
         "NB-067 + aligned as 4th": .4*cb+.1*ms+.5*(sh+sha+shB+fb)/4}
    for k, p in V.items():
        rows.append(dict(variant=k, h=h, s=cell_mean(w["y"], p.argmax(1), w["stream"], w["context"])))
r = pd.DataFrame(rows).pivot(index="h", columns="variant", values="s"); n = len(r)
print(r.round(3).T.to_string())
for base in ("sh_ens (unaligned)", "NB-067 primary"):
    print("vs", base)
    for k in r.columns:
        dd = r[k] - r[base]
        print(f"  {k:26s} mean {r[k].mean():.4f} {dd.mean():+.4f} (SE {dd.std(ddof=1)/np.sqrt(n) if n>1 else float('nan'):.4f}) up {(dd>0).sum()}/{n}")
