"""NB-089 Phase B: joint training of the six BatchNorm families of hybrid H with BNCI 2015-004 added.

For every unit (the known configuration: P04/P10 sessions 2/3 held out; and the eight LOSO folds),
retrain sh, shB, fb on raw and causally aligned input, three seeds each (18 nets, 45 epochs, the
NB-065/067 hyper-parameters and the NB-083 seed formula), on the unit's PROTEUS training windows plus
all external windows from `outputs/NB-089/external_bnci2015004.npz` (built by NB-089a).

Primary (pre-declared): each external subject is one more group in the subject-balanced weights, so a
BNCI subject weighs the same as a PROTEUS subject (--ext-weight 1.0).  External sessions are aligned with
the same causal procedure and the same prior (the unit's PROTEUS training mean covariance), which is what
the packaged `align_prior` would be.

Each net's held-out probabilities are saved plain and with causal AdaBN (n0 = 30).  Scoring fuses them
exactly as the NB-087 package runs (0.40 covbal, 0.10 ms/msa, 0.50 nets; then prior equalisation,
gamma 1, n0 30), against the NB-087 configuration built from the saved NB-083 nets.

Pre-declared gate (unseen-subject lever): LOSO mean >= reference + 0.02 with >= 5/8 folds up, and
P04/P10 later sessions mean >= reference - 0.01.

Resumable: one checkpoint per net in <out>/parts, one npz per unit, all written atomically.
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402
from run_nb079_known_participant_specialists import HELD_STREAMS, RAW_CACHE as RAW_ALL, load_all, predict, train_net  # noqa: E402
from run_nb083_adabn_full_hybrid import FAMILIES, adabn_predict, dev  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
EXT = O / "NB-089/external_bnci2015004.npz"
FAMS = ("sh", "sha", "shB", "shBa", "fb", "fba")
SESSION = {4: "P04 s2", 5: "P04 s3", 12: "P10 s2", 13: "P10 s3"}
m3 = lambda z, k, suf="": np.mean([z[f"{k}{i}{suf}"] for i in range(3)], 0)


def out_dir(ext_weight):
    return O / "NB-089" / ("joint" if ext_weight == 1.0 else f"joint_w{ext_weight:g}")


def atomic_torch_save(obj, path):
    tmp = path.with_suffix(".tmp"); torch.save(obj, tmp); os.replace(tmp, path)


def load_ext():
    z = np.load(EXT)
    return z["x"].astype(np.float32), z["y"].astype(np.int64), z["subject"], z["stream"]


def run_unit(name, d, raw, train_mask, held_mask, ext, epochs, out, ext_weight):
    path = out / f"probs_{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    parts = out / "parts"; parts.mkdir(parents=True, exist_ok=True)
    prior = window_cov(raw.astype(np.float64))[train_mask].mean(0)
    aligned = causal_align(raw, d["stream"], prior)
    ex, ey, es, est = ext
    ex_al = causal_align(ex, est, prior)
    n_tr = int(train_mask.sum())
    w = group_weights(np.concatenate([d["subject"][train_mask], es]))
    w[n_tr:] *= ext_weight; w = w / w.mean()
    y_tr = np.concatenate([d["y"][train_mask], ey])
    st_held = d["stream"][held_mask]
    res = dict(y=d["y"][held_mask], stream=st_held, context=d["context"][held_mask])
    for suffix, x, xe in (("", raw, ex), ("a", aligned, ex_al)):
        x_tr = np.concatenate([x[train_mask], xe])
        for fam, (cls, wd, base) in FAMILIES.items():
            for i, off in enumerate(SEED_OFFSETS):
                key = f"{fam}{suffix}{i}"; part = parts / f"{name}_{key}.pt"
                if part.exists():
                    state = torch.load(part, map_location="cpu", weights_only=True)
                else:
                    seed = base + off + (0 if suffix else 50) + sum(map(ord, name)) % 97
                    state = train_net(cls, wd, seed, x_tr, y_tr, w, epochs, 1e-3, 64, dev)
                    atomic_torch_save(state, part)
                model = cls(x.shape[1]).to(dev); model(torch.from_numpy(x[:2]).to(dev))
                model.load_state_dict(state); model.eval()
                res[key] = predict(cls, state, x[held_mask], dev)
                res[f"{key}_adabn30"] = adabn_predict(model, x[held_mask], st_held, 30.0)
                print(name, key, flush=True)
        del x_tr
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
    print("done", name, flush=True)


def score(out):
    rows = []; ref_name = "NB-087 config (NB-083 nets)"; new_name = "NB-089 joint nets"

    def add(scope, unit, y, st, ctx, cb, ms, msa, nets_ref, nets_new):
        H = lambda nets: 0.4 * cb + 0.1 * (ms + msa) / 2 + 0.5 * np.mean([nets[f] for f in FAMS], 0)
        sc = lambda p: cell_mean(y, equalise(p, st, 1.0, 30, False).argmax(1), st, ctx)
        rows.append(dict(scope=scope, unit=unit, variant=ref_name, score=sc(H(nets_ref))))
        rows.append(dict(scope=scope, unit=unit, variant=new_name, score=sc(H(nets_new))))
        rows.append(dict(scope=scope, unit=unit, variant="nets only, ref", score=cell_mean(y, np.mean([nets_ref[f] for f in FAMS], 0).argmax(1), st, ctx)))
        rows.append(dict(scope=scope, unit=unit, variant="nets only, NB-089", score=cell_mean(y, np.mean([nets_new[f] for f in FAMS], 0).argmax(1), st, ctx)))

    for f in sorted(out.glob("probs_subject_*.npz")):
        h = int(f.stem.split("_")[-1]); z = np.load(f); z83 = np.load(O / f"NB-083/probs_subject_{h}.npz")
        assert np.array_equal(z["y"], z83["y"]) and np.array_equal(z["stream"], z83["stream"]), f"fold {h} mismatch"
        w, b = (np.load(O / f"NB-{n}/probs_subject_{h}.npz") for n in ("065", "072"))
        add("loso", f"S{h}", z["y"], z["stream"], z["context"], w["covbal"], m3(w, "ms"), m3(b, "msa"),
            {fam: m3(z83, fam, "_adabn30") for fam in FAMS}, {fam: m3(z, fam, "_adabn30") for fam in FAMS})
    kp = out / "probs_known.npz"
    if kp.exists():
        z = np.load(kp); z83 = np.load(O / "NB-083/probs_known.npz")
        assert np.array_equal(z["y"], z83["y"]) and np.array_equal(z["stream"], z83["stream"]), "known mismatch"
        g = np.load(O / "NB-079/global_probs.npz"); cv = np.load(O / "NB-079/cov_probs.npz")
        for s in sorted(SESSION):
            m = z["stream"] == s
            add("known", SESSION[s], z["y"][m], z["stream"][m], z["context"][m], cv["covbal"][m], m3(g, "ms")[m], m3(g, "msa")[m],
                {fam: m3(z83, fam, "_adabn30")[m] for fam in FAMS}, {fam: m3(z, fam, "_adabn30")[m] for fam in FAMS})
    r = pd.DataFrame(rows); tmp = out / "results_nb089.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, out / "results_nb089.csv")
    pd.set_option("display.width", 220); gate = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if t.empty: continue
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string()); print("\nmean:"); print(t.mean().round(4).to_string())
        dd = t[new_name] - t[ref_name]
        print(f"  {new_name} vs {ref_name}: {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {(dd > 0).sum()}/{len(dd)}")
        gate[scope] = (dd.mean(), int((dd > 0).sum()), len(dd))
    if len(gate) == 2:
        lo, kn = gate["loso"], gate["known"]
        ok = lo[0] >= 0.02 and lo[1] >= 5 and kn[0] >= -0.01
        print(f"\nGATE: LOSO {lo[0]:+.4f} up {lo[1]}/{lo[2]} (>= +0.02, >= 5/8), known {kn[0]:+.4f} (>= -0.01) -> {'PASS' if ok else 'FAIL'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--ext-weight", type=float, default=1.0, help="per-subject weight of external subjects (primary 1.0)")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--skip-known", action="store_true")
    a = ap.parse_args()
    out = out_dir(a.ext_weight); out.mkdir(parents=True, exist_ok=True)
    if not a.score_only:
        if not EXT.exists():
            sys.exit(f"missing {EXT}: run scripts/run_nb089a_build_external_cache.py first")
        ext = load_ext()
        if not a.skip_known:
            d, raw = load_all(COV_CACHE, RAW_ALL); held = np.isin(d["stream"], HELD_STREAMS)
            run_unit("known", d, raw, ~held, held, ext, a.epochs, out, a.ext_weight)
            del d, raw
        d, raw = load_joined(COV_CACHE, RAW_CACHE)
        for h in np.unique(d["subject"]):
            run_unit(f"subject_{h}", d, raw, d["subject"] != h, d["subject"] == h, ext, a.epochs, out, a.ext_weight)
    score(out)


if __name__ == "__main__":
    main()
