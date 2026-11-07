"""Score NB-083: hybrid H with causal AdaBN on all BatchNorm nets, LOSO and P04/P10 later sessions."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
SESSION = {4: "P04 s2", 5: "P04 s3", 12: "P10 s2", 13: "P10 s3"}
FAMS = ("sh", "sha", "shB", "shBa", "fb", "fba")
m3 = lambda z, k, suf="": np.mean([z[f"{k}{i}{suf}"] for i in range(3)], 0)


def H(cb, ms, msa, nets):
    return 0.4 * cb + 0.1 * (ms + msa) / 2 + 0.5 * np.mean([nets[f] for f in FAMS], 0)


def main():
    rows = []
    for f in sorted((O / "NB-083").glob("probs_subject_*.npz")):
        h = int(f.stem.split("_")[-1]); z = np.load(f)
        w, z7, a, b = (np.load(O / f"NB-{n}" / f"probs_subject_{h}.npz") for n in ("065", "067", "070", "072"))
        cb, ms, msa = w["covbal"], m3(w, "ms"), m3(b, "msa"); y, st, ctx = z["y"], z["stream"], z["context"]
        sc = lambda p: cell_mean(y, p.argmax(1), st, ctx)
        orig = {"sh": m3(w, "sh"), "sha": m3(a, "sha"), "shB": m3(z7, "shB"), "shBa": m3(b, "shBa"), "fb": m3(z7, "fb"), "fba": m3(b, "fba")}
        rows.append(dict(scope="loso", unit=h, variant="H original (NB-073)", score=sc(H(cb, ms, msa, orig))))
        for suf, name in [("", "H_plain")] + [(f"_adabn{n}", f"H_adabn{n}") for n in (10, 30, 100)]:
            nets = {fam: m3(z, fam, suf) for fam in FAMS}
            rows.append(dict(scope="loso", unit=h, variant=name, score=sc(H(cb, ms, msa, nets))))
            rows.append(dict(scope="loso", unit=h, variant=name.replace("H_", "nets_"), score=sc(np.mean([nets[f] for f in FAMS], 0))))
    kp = O / "NB-083/probs_known.npz"
    if kp.exists():
        z = np.load(kp); g = np.load(O / "NB-079/global_probs.npz"); cv = np.load(O / "NB-079/cov_probs.npz")
        for s in np.unique(z["stream"]):
            m = z["stream"] == s; y, st, ctx = z["y"][m], z["stream"][m], z["context"][m]
            sc = lambda p: cell_mean(y, p[m].argmax(1), st, ctx)
            cb, ms, msa = cv["covbal"], m3(g, "ms"), m3(g, "msa")
            for suf, name in [("", "H_plain")] + [(f"_adabn{n}", f"H_adabn{n}") for n in (10, 30, 100)]:
                nets = {fam: m3(z, fam, suf) for fam in FAMS}
                rows.append(dict(scope="known", unit=SESSION[int(s)], variant=name, score=sc(H(cb, ms, msa, nets))))
                rows.append(dict(scope="known", unit=SESSION[int(s)], variant=name.replace("H_", "nets_"), score=sc(np.mean([nets[f] for f in FAMS], 0))))
    r = pd.DataFrame(rows); r.to_csv(O / "NB-083/results_nb083.csv", index=False)
    pd.set_option("display.width", 220)
    gate = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if t.empty:
            continue
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string()); print("\nmean:"); print(t.mean().round(4).to_string())
        for v in t.columns:
            if v.startswith("H_adabn"):
                dd = t[v] - t["H_plain"]
                print(f"  {v:10s} vs H_plain {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {(dd > 0).sum()}/{len(dd)} per-unit {np.round(dd.values, 3)}")
                if v == "H_adabn30":
                    gate[scope] = (dd.mean(), int((dd > 0).sum()))
    if len(gate) == 2:
        ok = gate["loso"][0] >= -0.01 and gate["known"][0] >= 0.02 and gate["known"][1] >= 3
        print(f"\nGATE (n0=30): LOSO {gate['loso'][0]:+.4f} (>= -0.01), known {gate['known'][0]:+.4f} up {gate['known'][1]}/4 (>= +0.02, >= 3/4) -> {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
