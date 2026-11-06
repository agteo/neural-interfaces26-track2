import sys, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
O = {n: ROOT / f"tracks/bci_decoding/outputs/NB-{n}" for n in ("065", "067", "070", "072", "073", "075", "076")}
m = lambda zz, k: np.mean([zz[f"{k}{i}"] for i in range(3)], 0)


def blends(cb, ms, msa, sh, sha, shB, shBa, fb, fba, A, B, C):
    bp6 = [sh, sha, shB, shBa, fb, fba]
    return {"H (hybrid)": .4*cb+.1*(ms+msa)/2+.5*np.mean(bp6, 0),
            "H2 (+A,B,C)": .4*cb+.1*(ms+msa)/2+.5*np.mean(bp6 + [A, B, C], 0),
            "H2 replace sh/sha": .4*cb+.1*(ms+msa)/2+.5*np.mean([shB, shBa, fb, fba, A, B, C], 0),
            "ABC only + cov": .4*cb+.6*np.mean([A, B, C], 0),
            "H2 cov .3": .3*cb+.1*(ms+msa)/2+.6*np.mean(bp6 + [A, B, C], 0),
            "H2 no ms": .4*cb+.6*np.mean(bp6 + [A, B, C], 0)}


rows = []
for f in sorted(glob.glob(str(O["075"] / "probs_subject_*.npz"))):
    h = int(Path(f).stem.split("_")[-1])
    w, z, a, b, c = (np.load(O[n] / f"probs_subject_{h}.npz") for n in ("065", "067", "070", "072", "075"))
    V = blends(w["covbal"], m(w, "ms"), m(b, "msa"), m(w, "sh"), m(a, "sha"), m(z, "shB"), m(b, "shBa"), m(z, "fb"), m(b, "fba"), m(c, "A"), m(c, "B"), m(c, "C"))
    for k, p in V.items():
        rows.append(dict(variant=k, h=h, s=cell_mean(w["y"], p.argmax(1), w["stream"], w["context"])))
r = pd.DataFrame(rows).pivot(index="h", columns="variant", values="s"); n = len(r)
print("LOSO")
for k in r.columns:
    dd = r[k] - r["H (hybrid)"]
    print(f"  {k:20s} {r[k].mean():.4f} vs H {dd.mean():+.4f} (SE {dd.std(ddof=1)/np.sqrt(n):.4f}) up {(dd>0).sum()}/{n}")
p = []
for s in (2, 3):
    fa, fb_ = O["073"] / f"p10_session_{s}.npz", O["076"] / f"p10_session_{s}.npz"
    if not (fa.exists() and fb_.exists()): continue
    z, y = np.load(fa), np.load(fb_)
    V = blends(z["covbal"], m(z, "ms"), m(z, "msa"), m(z, "sh"), m(z, "sha"), m(z, "shB"), m(z, "shBa"), m(z, "fb"), m(z, "fba"), m(y, "A"), m(y, "B"), m(y, "C"))
    for k, q in V.items():
        p.append(dict(variant=k, s=s, v=cell_mean(z["y"], q.argmax(1), z["stream"], z["context"])))
if p:
    t = pd.DataFrame(p).pivot(index="variant", columns="s", values="v")
    t["d2_vs_H"] = t[2] - t.loc["H (hybrid)", 2]; t["d3_vs_H"] = t[3] - t.loc["H (hybrid)", 3]
    print("\nP10"); print(t.round(4).to_string())
