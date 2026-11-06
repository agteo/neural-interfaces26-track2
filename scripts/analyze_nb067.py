import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
o65, o67 = ROOT / "tracks/bci_decoding/outputs/NB-065", ROOT / "tracks/bci_decoding/outputs/NB-067"
rows = []
for f in sorted(glob.glob(str(o67 / "probs_subject_*.npz"))):
    h = int(Path(f).stem.split("_")[-1]); z = np.load(f); w = np.load(o65 / f"probs_subject_{h}.npz")
    m = lambda zz, k: np.mean([zz[f"{k}{i}"] for i in range(3)], 0)
    ms, sh, shB, fb = m(w, "ms"), m(w, "sh"), m(z, "shB"), m(z, "fb"); cb = w["covbal"]
    bp = (sh + shB + fb) / 3
    V = {"shB_ens": shB, "fb_ens": fb, "bandpower3_ens": bp,
         "NB-065 primary": .5*cb+.25*ms+.25*sh,
         "PRIMARY .4cb+.1ms+.5bp3": .4*cb+.1*ms+.5*bp,
         ".5cb+.25ms+.25bp3": .5*cb+.25*ms+.25*bp,
         ".4cb+.6bp3": .4*cb+.6*bp,
         ".4cb+.1ms+.25sh+.25fb": .4*cb+.1*ms+.25*sh+.25*fb}
    for k, p in V.items():
        rows.append(dict(variant=k, h=h, s=cell_mean(w["y"], p.argmax(1), w["stream"], w["context"])))
r = pd.DataFrame(rows).pivot(index="h", columns="variant", values="s")
print(r.round(3).T.to_string()); base = r["NB-065 primary"]; n = len(r)
for k in r.columns:
    dd = r[k] - base
    print(f"{k:28s} mean {r[k].mean():.4f} vs NB-065 {dd.mean():+.4f} (SE {dd.std(ddof=1)/np.sqrt(n) if n>1 else float('nan'):.4f}) up {(dd>0).sum()}/{n}")
