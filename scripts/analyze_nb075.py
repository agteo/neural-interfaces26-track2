import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
O = {n: ROOT / f"tracks/bci_decoding/outputs/NB-{n}" for n in ("065", "070", "075")}
m = lambda zz, k: np.mean([zz[f"{k}{i}"] for i in range(3)], 0)
rows = []
for f in sorted(glob.glob(str(O["075"] / "probs_subject_*.npz"))):
    h = int(Path(f).stem.split("_")[-1]); z, a, w = np.load(f), np.load(O["070"] / f"probs_subject_{h}.npz"), np.load(O["065"] / f"probs_subject_{h}.npz")
    V = {"base sha_ens": m(a, "sha"), "A mixup+LS": m(z, "A"), "B chan-drop+noise": m(z, "B"), "C wd+SWA": m(z, "C"),
         "A+B+C": (m(z, "A") + m(z, "B") + m(z, "C")) / 3, "base+A+B+C": (m(a, "sha") + m(z, "A") + m(z, "B") + m(z, "C")) / 4}
    for k, p in V.items():
        rows.append(dict(variant=k, h=h, s=cell_mean(w["y"], p.argmax(1), w["stream"], w["context"])))
r = pd.DataFrame(rows).pivot(index="h", columns="variant", values="s"); n = len(r)
print(r.round(3).T.to_string())
for k in r.columns:
    dd = r[k] - r["base sha_ens"]
    print(f"{k:20s} mean {r[k].mean():.4f} vs base {dd.mean():+.4f} (SE {dd.std(ddof=1)/np.sqrt(n) if n>1 else float('nan'):.4f}) up {(dd>0).sum()}/{n}")
