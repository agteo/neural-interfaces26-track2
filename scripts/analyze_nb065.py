import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
out = ROOT / "tracks/bci_decoding/outputs/NB-065"
rows = []
for f in sorted(glob.glob(str(out / "probs_subject_*.npz"))):
    z = np.load(f); h = int(Path(f).stem.split("_")[-1])
    ms = np.mean([z[f"ms{i}"] for i in range(3)], 0); sh = np.mean([z[f"sh{i}"] for i in range(3)], 0)
    V = {"cov": z["cov"], "covbal": z["covbal"], "ms_ens": ms, "sh_ens": sh,
         "cov+ms 65/35 (NB-057)": .65*z["cov"]+.35*ms,
         "covbal+ms 65/35": .65*z["covbal"]+.35*ms,
         "cov+ms+sh 50/25/25": .5*z["cov"]+.25*ms+.25*sh,
         "PRIMARY covbal+ms+sh 50/25/25": .5*z["covbal"]+.25*ms+.25*sh,
         "ms+sh 50/50": .5*ms+.5*sh}
    for k, p in V.items():
        rows.append(dict(variant=k, h=h, s=cell_mean(z["y"], p.argmax(1), z["stream"], z["context"])))
r = pd.DataFrame(rows).pivot(index="h", columns="variant", values="s")
print(r.round(3).T.to_string())
base = r["cov+ms 65/35 (NB-057)"]
print("\nfolds:", len(r))
for k in r.columns:
    dd = r[k] - base
    print(f"{k:34s} mean {r[k].mean():.4f}  vs NB-057 {dd.mean():+.4f} (SE {dd.std(ddof=1)/np.sqrt(len(dd)) if len(dd)>1 else float('nan'):.4f}) up {(dd>0).sum()}/{len(dd)}")
