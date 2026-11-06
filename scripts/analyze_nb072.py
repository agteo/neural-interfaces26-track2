import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
O = {n: ROOT / f"tracks/bci_decoding/outputs/NB-{n}" for n in ("065", "067", "070", "072")}
rows = []
for f in sorted(glob.glob(str(O["072"] / "probs_subject_*.npz"))):
    h = int(Path(f).stem.split("_")[-1])
    w, z, a, b = (np.load(O[n] / f"probs_subject_{h}.npz") for n in ("065", "067", "070", "072"))
    m = lambda zz, k: np.mean([zz[f"{k}{i}"] for i in range(3)], 0)
    sh, shB, fb, ms, cb = m(w, "sh"), m(z, "shB"), m(z, "fb"), m(w, "ms"), w["covbal"]
    sha, msa, shBa, fba = m(a, "sha"), m(b, "msa"), m(b, "shBa"), m(b, "fba")
    V = {"msa_ens": msa, "shBa_ens": shBa, "fba_ens": fba,
         "NB-067": .4*cb+.1*ms+.5*(sh+shB+fb)/3,
         "NB-070 blend": .4*cb+.1*ms+.5*(sha+shB+fb)/3,
         "PRIMARY all aligned": .4*cb+.1*msa+.5*(sha+shBa+fba)/3,
         "aligned bp only .4cb+.6bp": .4*cb+.6*(sha+shBa+fba)/3,
         "no cov .1msa+.9bp": .1*msa+.9*(sha+shBa+fba)/3,
         "sha+shBa 50/50 +.4cb": .4*cb+.3*sha+.3*shBa}
    for k, p in V.items():
        rows.append(dict(variant=k, h=h, s=cell_mean(w["y"], p.argmax(1), w["stream"], w["context"])))
r = pd.DataFrame(rows).pivot(index="h", columns="variant", values="s"); n = len(r)
print(r.round(3).T.to_string())
for base in ("NB-070 blend",):
    for k in r.columns:
        dd = r[k] - r[base]
        print(f"{k:28s} mean {r[k].mean():.4f} vs {base} {dd.mean():+.4f} (SE {dd.std(ddof=1)/np.sqrt(n) if n>1 else float('nan'):.4f}) up {(dd>0).sum()}/{n}")
