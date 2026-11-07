"""Score NB-079 (fingerprint-gated specialists) and NB-080 (P04 guard of global H) offline."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs/NB-079"
SESSION = {4: ("P04", 2), 5: ("P04", 3), 12: ("P10", 2), 13: ("P10", 3)}
OWNER = {4: 3, 5: 3, 12: 9, 13: 9}
TAU = 0.9


def hybrid(z, prefix, cb):
    m = lambda k: np.mean([z[f"{prefix}{k}{i}"] for i in range(3)], 0)
    bp6 = (m("sh") + m("sha") + m("shB") + m("shBa") + m("fb") + m("fba")) / 6
    return 0.4 * cb + 0.1 * (m("ms") + m("msa")) / 2 + 0.5 * bp6


def running_posterior(logp):
    """Causal: cumulative sum of per-window log-posteriors within one session, uniform prior."""
    s = np.cumsum(logp, 0); s -= s.max(1, keepdims=True); p = np.exp(s); return p / p.sum(1, keepdims=True)


def main():
    g, sp, cv, fp = (np.load(O / f) for f in ("global_probs.npz", "specialist_probs.npz", "cov_probs.npz", "fingerprint.npz"))
    y, stream, ctx = g["y"], g["stream"], g["context"]
    classes = list(fp["classes"])
    rows = []
    for s in np.unique(stream):
        m = stream == s; owner = OWNER[int(s)]
        pg = hybrid(g, "", cv["covbal"])[m]
        ps = hybrid(sp, f"s{owner}_", cv[f"s{owner}_covbal"])[m]
        post = running_posterior(fp["logp_held"][m]); leader = np.array(classes)[post.argmax(1)]; conf = post.max(1)
        w = np.where((conf >= TAU) & (leader == owner), conf, 0.0)[:, None]      # dispatch to leader's specialist
        wrong_leader = ((conf >= TAU) & (leader != owner)).mean()
        variants = {"global H": pg, "specialist H (oracle w=1)": ps, "gated (primary)": w * ps + (1 - w) * pg,
                    "fixed 50/50": 0.5 * ps + 0.5 * pg}
        for name, p in variants.items():
            pred = p.argmax(1); rec = confusion_matrix(y[m], pred, labels=[0, 1, 2], normalize="true").diagonal()
            rows.append(dict(participant=SESSION[int(s)][0], session=SESSION[int(s)][1], variant=name,
                             cell=cell_mean(y[m], pred, stream[m], ctx[m]), rec0=rec[0], rec1=rec[1], rec2=rec[2],
                             early20=(pred[:20] == y[m][:20]).mean(), identified_frac=(w[:, 0] > 0).mean(),
                             first_confident=int(np.argmax(w[:, 0] > 0)) if (w[:, 0] > 0).any() else -1,
                             wrong_leader_frac=wrong_leader))
    r = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("== NB-080: global H on known participants' later sessions, and NB-079 gated specialists ==")
    print(r.round(4).to_string(index=False))
    t = r.pivot(index=["participant", "session"], columns="variant", values="cell")
    print("\nmean over 4 sessions:"); print(t.mean().round(4).to_string())
    for v in t.columns:
        if v != "global H":
            dd = t[v] - t["global H"]
            print(f"  {v:28s} vs global H {dd.mean():+.4f}  improved {(dd > 0).sum()}/4  per-session {np.round(dd.values, 4)}")
    # false-match: each participant held out of the fingerprint entirely
    print("\n== fingerprint false-match on unseen participants (leave-one-participant-out) ==")
    fm = []
    for subj in sorted({int(k[3:-8]) for k in fp.files if k.startswith("loo") and k.endswith("_classes")}):
        lp, st = fp[f"loo{subj}_logp"], fp[f"loo{subj}_stream"]
        for s in np.unique(st):
            post = running_posterior(lp[st == s]); conf = post.max(1)
            fm.append(dict(unseen=subj, stream=int(s), n=len(conf), max_conf=conf.max(),
                           **{f"frac_ge_{t}": (conf >= t).mean() for t in (0.5, 0.9, 0.99)}))
    f = pd.DataFrame(fm); print(f.round(4).to_string(index=False))
    print(f"\nwindow-weighted false-match rate at tau={TAU}: {np.average(f['frac_ge_0.9'], weights=f['n']):.4f} "
          f"(gate <= 0.05); streams with any window >= {TAU}: {(f['max_conf'] >= TAU).sum()}/{len(f)}")
    r.to_csv(O / "results_nb079.csv", index=False); f.to_csv(O / "false_match_nb079.csv", index=False)


if __name__ == "__main__":
    main()
