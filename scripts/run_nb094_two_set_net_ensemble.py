"""NB-094: ensemble the NB-083 nets with the independently trained NB-093 session-BN nets (36 nets).

Inference-only on saved held-out probabilities. NB-093's session-BN nets scored level with NB-083's
(LOSO -0.002, known -0.001 in the NB-087 configuration), so they are a second, independently trained
set of the six BatchNorm families x 3 seeds. Net part of hybrid H = mean of the two sets' AdaBN-n0-30
net averages; everything else as NB-087 (0.40 covbal + 0.10 ms/msa + 0.50 nets, prior equalisation
gamma 1, n0 30). Reference: NB-087 configuration from the NB-083 nets.

Pre-declared gate (paired per unit; pass if either holds):
  A: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
  B: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.
Writes outputs/NB-094/results_nb094.csv.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-094"
FAMS = ("sh", "sha", "shB", "shBa", "fb", "fba")
SESSION = {4: "P04 s2", 5: "P04 s3", 12: "P10 s2", 13: "P10 s3"}
REF, NEW = "NB-087 (NB-083 nets)", "NB-094 (NB-083 + NB-093 nets)"
m3 = lambda z, k, suf="": np.mean([z[f"{k}{i}{suf}"] for i in range(3)], 0)


def main():
    OUT.mkdir(parents=True, exist_ok=True); rows = []

    def add(scope, unit, y, st, ctx, cb, ms, msa, z83, z93, m=slice(None)):
        H = lambda nets: 0.4 * cb + 0.1 * (ms + msa) / 2 + 0.5 * nets
        sc = lambda p: cell_mean(y, equalise(p, st, 1.0, 30, False).argmax(1), st, ctx)
        nets = lambda zz: np.mean([m3(zz, f, "_adabn30")[m] for f in FAMS], 0)
        a, b = nets(z83), nets(z93); both = (a + b) / 2
        for v, s in ((REF, sc(H(a))), ("NB-093 nets alone", sc(H(b))), (NEW, sc(H(both))),
                     ("nets only, NB-083", cell_mean(y, a.argmax(1), st, ctx)),
                     ("nets only, both", cell_mean(y, both.argmax(1), st, ctx))):
            rows.append(dict(scope=scope, unit=unit, variant=v, score=s))

    for f in sorted((O / "NB-093").glob("probs_subject_*.npz")):
        h = int(f.stem.split("_")[-1]); z93 = np.load(f); z83 = np.load(O / f"NB-083/probs_subject_{h}.npz")
        assert np.array_equal(z93["y"], z83["y"]) and np.array_equal(z93["stream"], z83["stream"])
        w, b = (np.load(O / f"NB-{n}/probs_subject_{h}.npz") for n in ("065", "072"))
        add("loso", f"S{h}", z83["y"], z83["stream"], z83["context"], w["covbal"], m3(w, "ms"), m3(b, "msa"), z83, z93)
    z93 = np.load(O / "NB-093/probs_known.npz"); z83 = np.load(O / "NB-083/probs_known.npz")
    assert np.array_equal(z93["y"], z83["y"]) and np.array_equal(z93["stream"], z83["stream"])
    g = np.load(O / "NB-079/global_probs.npz"); cv = np.load(O / "NB-079/cov_probs.npz")
    for s in sorted(SESSION):
        m = z83["stream"] == s
        add("known", SESSION[s], z83["y"][m], z83["stream"][m], z83["context"][m], cv["covbal"][m],
            m3(g, "ms")[m], m3(g, "msa")[m], z83, z93, m)

    r = pd.DataFrame(rows); tmp = OUT / "results_nb094.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb094.csv")
    pd.set_option("display.width", 220); gate = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string()); print("mean:"); print(t.mean().round(4).to_string())
        for v, base in ((NEW, REF), ("NB-093 nets alone", REF), ("nets only, both", "nets only, NB-083")):
            dd = t[v] - t[base]
            print(f"  {v} vs {base}: {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {(dd > 0).sum()}/{len(dd)}")
            if v == NEW: gate[scope] = (dd.mean(), int((dd > 0).sum()), len(dd))
    lo, kn = gate["loso"], gate["known"]
    a = lo[0] >= 0.02 and lo[1] >= 5 and kn[0] >= -0.01
    b = lo[0] >= -0.01 and kn[0] >= 0.02 and kn[1] >= 3
    print(f"\nGATE: LOSO {lo[0]:+.4f} up {lo[1]}/{lo[2]}, known {kn[0]:+.4f} up {kn[1]}/{kn[2]}"
          f" -> A {'pass' if a else 'fail'}, B {'pass' if b else 'fail'} -> {'PASS' if a or b else 'FAIL'}")


if __name__ == "__main__":
    main()
