"""Score NB-081 (causal AdaBN) and NB-082 (session-shift augmentation) on LOSO and P04/P10."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
SESSION = {4: "P04 s2", 5: "P04 s3", 12: "P10 s2", 13: "P10 s3"}
m3 = lambda z, k: np.mean([z[f"{k}{i}"] for i in range(3)], 0)


def variants(z):
    """Six-net ensembles (raw + aligned) for each recipe x inference mode."""
    out = {}
    for rec in ("B", "Baug"):
        for mode in ("", "_adabn"):
            out[rec + mode.replace("_", "+")] = (m3(z, rec) if not mode else np.mean([z[f"{rec}{i}_adabn"] for i in range(3)], 0),
                                                 m3(z, rec + "a") if not mode else np.mean([z[f"{rec}a{i}_adabn"] for i in range(3)], 0))
    return out


def h_blend(cb, ms, msa, sh, sha, shB, shBa, fb, fba):
    return 0.4 * cb + 0.1 * (ms + msa) / 2 + 0.5 * (sh + sha + shB + shBa + fb + fba) / 6


def main():
    rows = []
    # ---------------- LOSO ----------------
    for f in sorted((O / "NB-081").glob("probs_subject_*.npz")):
        h = int(f.stem.split("_")[-1]); z = np.load(f)
        w, z7, a, b = (np.load(O / f"NB-{n}" / f"probs_subject_{h}.npz") for n in ("065", "067", "070", "072"))
        y, st, ctx = z["y"], z["stream"], z["context"]
        sc = lambda p: cell_mean(y, p.argmax(1), st, ctx)
        ref_sh, ref_sha = m3(w, "sh"), m3(a, "sha")
        rows.append(dict(scope="loso", unit=h, variant="sh+sha (NB-065/070, unregularised)", score=sc((ref_sh + ref_sha) / 2)))
        rows.append(dict(scope="loso", unit=h, variant="H (reference)", score=sc(h_blend(w["covbal"], m3(w, "ms"), m3(b, "msa"), ref_sh, ref_sha, m3(z7, "shB"), m3(b, "shBa"), m3(z7, "fb"), m3(b, "fba")))))
        for name, (pr, pa) in variants(z).items():
            rows.append(dict(scope="loso", unit=h, variant=f"nets {name}", score=sc((pr + pa) / 2)))
            rows.append(dict(scope="loso", unit=h, variant=f"H with {name}", score=sc(h_blend(w["covbal"], m3(w, "ms"), m3(b, "msa"), pr, pa, m3(z7, "shB"), m3(b, "shBa"), m3(z7, "fb"), m3(b, "fba")))))
    # ---------------- known participants ----------------
    kp = O / "NB-081/probs_known.npz"
    if kp.exists():
        z = np.load(kp); g = np.load(O / "NB-079/global_probs.npz"); cv = np.load(O / "NB-079/cov_probs.npz")
        for s in np.unique(z["stream"]):
            m = z["stream"] == s; y, st, ctx = z["y"][m], z["stream"][m], z["context"][m]
            sc = lambda p: cell_mean(y, p[m].argmax(1), st, ctx)
            G = {k: m3(g, k) for k in ("ms", "msa", "sh", "sha", "shB", "shBa", "fb", "fba")}
            rows.append(dict(scope="known", unit=SESSION[int(s)], variant="sh+sha (NB-079 global)", score=sc((G["sh"] + G["sha"]) / 2)))
            rows.append(dict(scope="known", unit=SESSION[int(s)], variant="H (reference)", score=sc(h_blend(cv["covbal"], G["ms"], G["msa"], G["sh"], G["sha"], G["shB"], G["shBa"], G["fb"], G["fba"]))))
            if "nb079_sh0_adabn" in z.files:
                A = {k: np.mean([z[f"nb079_{k}{i}_adabn"] for i in range(3)], 0) for k in ("sh", "sha", "shB", "shBa")}
                rows.append(dict(scope="known", unit=SESSION[int(s)], variant="sh+sha (NB-079 global)+adabn", score=sc((A["sh"] + A["sha"]) / 2)))
                rows.append(dict(scope="known", unit=SESSION[int(s)], variant="H with adabn on sh,sha,shB,shBa", score=sc(h_blend(cv["covbal"], G["ms"], G["msa"], A["sh"], A["sha"], A["shB"], A["shBa"], G["fb"], G["fba"]))))
            for name, (pr, pa) in variants(z).items():
                rows.append(dict(scope="known", unit=SESSION[int(s)], variant=f"nets {name}", score=sc((pr + pa) / 2)))
                rows.append(dict(scope="known", unit=SESSION[int(s)], variant=f"H with {name}", score=sc(h_blend(cv["covbal"], G["ms"], G["msa"], pr, pa, G["shB"], G["shBa"], G["fb"], G["fba"]))))
    r = pd.DataFrame(rows); r.to_csv(O / "NB-081/results_nb081_082.csv", index=False)
    pd.set_option("display.width", 220)
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if t.empty:
            continue
        print(f"\n== {scope} ==  (n units = {len(t)})"); print(t.round(4).to_string())
        print("\nmean:"); print(t.mean().round(4).to_string())
        pairs = [("nets B+adabn", "nets B", "NB-081 primary"), ("nets Baug", "nets B", "NB-082 primary"),
                 ("nets Baug+adabn", "nets B", "both"), ("H with B", "H (reference)", "H: B replaces sh/sha"),
                 ("H with B+adabn", "H (reference)", "H: B+adabn"), ("H with Baug", "H (reference)", "H: Baug"),
                 ("H with Baug+adabn", "H (reference)", "H: Baug+adabn")]
        if scope == "known" and "H with adabn on sh,sha,shB,shBa" in t.columns:
            pairs.append(("H with adabn on sh,sha,shB,shBa", "H (reference)", "H: NB-079 nets + adabn"))
        for a, b, label in pairs:
            if a in t.columns and b in t.columns:
                dd = t[a] - t[b]; n = len(dd)
                print(f"  {label:28s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(n):.4f}) up {(dd > 0).sum()}/{n}  per-unit {np.round(dd.values, 3)}")


if __name__ == "__main__":
    main()
