import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
O = {n: ROOT / f"tracks/bci_decoding/outputs/NB-{n}" for n in ("065", "067", "070", "072", "075", "077")}
m = lambda zz, k: np.mean([zz[f"{k}{i}"] for i in range(3)], 0)
rows = []
for f in sorted(glob.glob(str(O["077"] / "probs_subject_*.npz"))):
    h = int(Path(f).stem.split("_")[-1])
    w, z, a, b, c, r = (np.load(O[n] / f"probs_subject_{h}.npz") for n in ("065", "067", "070", "072", "075", "077"))
    cb, ms, msa = w["covbal"], m(w, "ms"), m(b, "msa")
    g6 = [m(w, "sh"), m(a, "sha"), m(z, "shB"), m(b, "shBa"), m(z, "fb"), m(b, "fba")]
    abc = [m(c, "A"), m(c, "B"), m(c, "C")]; shBr, fbr = m(r, "shBr"), m(r, "fbr")
    mk = lambda groups, wc=.4: wc*cb + .1*(ms+msa)/2 + (.9-wc)*np.mean(groups, 0)
    V = {"shBr_ens": shBr, "fbr_ens": fbr, "shBa_ens (unreg)": m(b, "shBa"), "fba_ens (unreg)": m(b, "fba"),
         "H": mk(g6), "H2": mk(g6 + abc), "H3 (H2+shBr+fbr)": mk(g6 + abc + [shBr, fbr]),
         "H3 replace shBa,fba": mk([g6[0], g6[1], g6[2], g6[4]] + abc + [shBr, fbr]),
         "regularised only": mk([m(a,'sha')] + abc + [shBr, fbr])}
    for k, p in V.items():
        rows.append(dict(variant=k, h=h, s=cell_mean(w["y"], p.argmax(1), w["stream"], w["context"])))
r = pd.DataFrame(rows).pivot(index="h", columns="variant", values="s"); n = len(r)
print(r.round(3).T.to_string())
for base in ("H2", "H"):
    print("vs", base)
    for k in r.columns:
        dd = r[k] - r[base]
        print(f"  {k:22s} {r[k].mean():.4f} {dd.mean():+.4f} (SE {dd.std(ddof=1)/np.sqrt(n) if n>1 else float('nan'):.4f}) up {(dd>0).sum()}/{n}")
