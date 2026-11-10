"""NB-090: cropped training and crop-averaged inference for the six BatchNorm families of hybrid H.

For every unit (the known configuration: P04/P10 sessions 2/3 held out; and the eight LOSO folds),
retrain sh, shB, fb on raw and causally aligned input, three seeds each (18 nets, 45 epochs, the
NB-065/067 hyper-parameters, NB-083 seed formula), but on random 3-s crops (360 of 480 samples,
a fresh offset per window per batch) instead of the full 4-s window.  The heads are LazyLinear, so a
cropped net only accepts 360-sample input.

Inference: each held-out window is cut into K crops at evenly spaced offsets over [0, 120]; every crop
position is run through causal AdaBN (n0 = 30) as its own acquisition-ordered sequence (each crop belongs
to the current window, so this stays causal), and the K softmax outputs are averaged.  Saved per net:
  {key}_c5_adabn30   primary: K = 5 (offsets 0, 30, 60, 90, 120)
  {key}_c1_adabn30   sensitivity: centre crop only (offset 60)
  {key}_c9_adabn30   sensitivity: K = 9 (offsets 0, 15, ..., 120)
  {key}_c5           sensitivity: K = 5 without AdaBN

Scoring fuses exactly as the NB-087 package runs (0.40 covbal, 0.10 ms/msa, 0.50 nets; then prior
equalisation, gamma 1, n0 30) against the NB-087 configuration built from the saved NB-083 nets
(known: NB-079 global checkpoints re-scored in NB-083).

Pre-declared gate (pass if either established gate holds, paired per unit; the primary variant only):
  A (unseen-subject): LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
  B (session-shift):  LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.

Resumable: one checkpoint per net in outputs/NB-090/parts, one npz per unit, all written atomically.
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402
from run_nb079_known_participant_specialists import HELD_STREAMS, RAW_CACHE as RAW_ALL, load_all, make, predict  # noqa: E402
from run_nb083_adabn_full_hybrid import FAMILIES, adabn_predict, dev  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-090"
CROP = 360                                   # 3 s at 120 Hz
OFFSETS = {"c1": (60,), "c5": (0, 30, 60, 90, 120), "c9": tuple(range(0, 121, 15))}
PRIMARY = "c5_adabn30"
FAMS = ("sh", "sha", "shB", "shBa", "fb", "fba")
SESSION = {4: "P04 s2", 5: "P04 s3", 12: "P10 s2", 13: "P10 s3"}
m3 = lambda z, k, suf="": np.mean([z[f"{k}{i}{suf}"] for i in range(3)], 0)


def train_crop_net(cls, wd, seed, x, y, w, epochs, lr, batch, crop):
    """As NB-079 train_net, but every window in every batch is a random `crop`-sample slice."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = make(cls, np.ascontiguousarray(x[:2, :, :crop]), dev)
    xt = torch.from_numpy(x); yt = torch.from_numpy(y.astype(np.int64)); wt = torch.from_numpy(w.astype(np.float32))
    g = torch.Generator().manual_seed(seed); span = x.shape[-1] - crop + 1; ar = torch.arange(crop)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for s in range(0, len(x), batch):
            b = perm[s:s + batch]; xb = xt[b]
            off = torch.randint(0, span, (len(b),), generator=g)
            idx = (off[:, None] + ar)[:, None, :].expand(-1, xb.shape[1], -1)
            xb = xb.gather(2, idx).to(dev)
            loss = (nn.functional.cross_entropy(model(xb), yt[b].to(dev), reduction="none") * wt[b].to(dev)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def crop(x, o):
    return np.ascontiguousarray(x[:, :, o:o + CROP])


def run_unit(name, d, raw, train_mask, held_mask, epochs):
    path = OUT / f"probs_{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    parts = OUT / "parts"; parts.mkdir(parents=True, exist_ok=True)
    aligned = causal_align(raw, d["stream"], window_cov(raw.astype(np.float64))[train_mask].mean(0))
    w_train = group_weights(d["subject"][train_mask]); y_train = d["y"][train_mask]
    st_held = d["stream"][held_mask]
    res = dict(y=d["y"][held_mask], stream=st_held, context=d["context"][held_mask])
    for suffix, x in (("", raw), ("a", aligned)):
        x_tr = np.ascontiguousarray(x[train_mask]); x_he = x[held_mask]
        crops = {o: crop(x_he, o) for o in sorted(set(sum(OFFSETS.values(), ())))}
        for fam, (cls, wd, base) in FAMILIES.items():
            for i, off in enumerate(SEED_OFFSETS):
                key = f"{fam}{suffix}{i}"; part = parts / f"{name}_{key}.pt"
                if part.exists():
                    state = torch.load(part, map_location="cpu", weights_only=True)
                else:
                    seed = base + off + (0 if suffix else 50) + sum(map(ord, name)) % 97
                    state = train_crop_net(cls, wd, seed, x_tr, y_train, w_train, epochs, 1e-3, 64, CROP)
                    tmp = part.with_suffix(".tmp"); torch.save(state, tmp); os.replace(tmp, part)
                model = make(cls, crops[0][:2], dev); model.load_state_dict(state); model.eval()
                ada = {o: adabn_predict(model, c, st_held, 30.0) for o, c in crops.items()}
                for v, offs in OFFSETS.items():
                    res[f"{key}_{v}_adabn30"] = np.mean([ada[o] for o in offs], 0)
                res[f"{key}_c5"] = np.mean([predict(cls, state, crops[o], dev) for o in OFFSETS["c5"]], 0)
                print(name, key, flush=True)
        del x_tr, crops
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
    print("done", name, flush=True)


def score():
    rows = []; ref = "NB-087 config (NB-083 nets)"
    variants = {f"NB-090 {v}": f"_{v}" for v in ("c5_adabn30", "c1_adabn30", "c9_adabn30", "c5")}
    prim = f"NB-090 {PRIMARY}"

    def add(scope, unit, y, st, ctx, cb, ms, msa, z83, z, m=slice(None)):
        H = lambda nets: 0.4 * cb + 0.1 * (ms + msa) / 2 + 0.5 * nets
        sc = lambda p: cell_mean(y, equalise(p, st, 1.0, 30, False).argmax(1), st, ctx)
        nets = lambda zz, suf: np.mean([m3(zz, f, suf)[m] for f in FAMS], 0)
        r_nets = nets(z83, "_adabn30")
        rows.append(dict(scope=scope, unit=unit, variant=ref, score=sc(H(r_nets))))
        rows.append(dict(scope=scope, unit=unit, variant="nets only, ref", score=cell_mean(y, r_nets.argmax(1), st, ctx)))
        for v, suf in variants.items():
            n = nets(z, suf)
            rows.append(dict(scope=scope, unit=unit, variant=v, score=sc(H(n))))
            if v == prim:
                rows.append(dict(scope=scope, unit=unit, variant="nets only, NB-090", score=cell_mean(y, n.argmax(1), st, ctx)))

    for f in sorted(OUT.glob("probs_subject_*.npz")):
        h = int(f.stem.split("_")[-1]); z = np.load(f); z83 = np.load(O / f"NB-083/probs_subject_{h}.npz")
        assert np.array_equal(z["y"], z83["y"]) and np.array_equal(z["stream"], z83["stream"]), f"fold {h} mismatch"
        w, b = (np.load(O / f"NB-{n}/probs_subject_{h}.npz") for n in ("065", "072"))
        add("loso", f"S{h}", z["y"], z["stream"], z["context"], w["covbal"], m3(w, "ms"), m3(b, "msa"), z83, z)
    kp = OUT / "probs_known.npz"
    if kp.exists():
        z = np.load(kp); z83 = np.load(O / "NB-083/probs_known.npz")
        assert np.array_equal(z["y"], z83["y"]) and np.array_equal(z["stream"], z83["stream"]), "known mismatch"
        g = np.load(O / "NB-079/global_probs.npz"); cv = np.load(O / "NB-079/cov_probs.npz")
        for s in sorted(SESSION):
            m = z["stream"] == s
            add("known", SESSION[s], z["y"][m], z["stream"][m], z["context"][m], cv["covbal"][m],
                m3(g, "ms")[m], m3(g, "msa")[m], z83, z, m)
    r = pd.DataFrame(rows); tmp = OUT / "results_nb090.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb090.csv")
    pd.set_option("display.width", 220); gate = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if t.empty: continue
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string()); print("\nmean:"); print(t.mean().round(4).to_string())
        for v in list(variants) + ["nets only, NB-090"]:
            base = "nets only, ref" if v.startswith("nets only") else ref
            dd = t[v] - t[base]
            print(f"  {v} vs {base}: {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {(dd > 0).sum()}/{len(dd)}")
            if v == prim:
                gate[scope] = (dd.mean(), int((dd > 0).sum()), len(dd))
    if len(gate) == 2:
        lo, kn = gate["loso"], gate["known"]
        a = lo[0] >= 0.02 and lo[1] >= 5 and kn[0] >= -0.01
        b = lo[0] >= -0.01 and kn[0] >= 0.02 and kn[1] >= 3
        print(f"\nGATE ({prim}): LOSO {lo[0]:+.4f} up {lo[1]}/{lo[2]}, known {kn[0]:+.4f} up {kn[1]}/{kn[2]}"
              f" -> A (unseen) {'pass' if a else 'fail'}, B (session) {'pass' if b else 'fail'}"
              f" -> {'PASS' if a or b else 'FAIL'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--skip-known", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.score_only:
        if not a.skip_known:
            d, raw = load_all(COV_CACHE, RAW_ALL); held = np.isin(d["stream"], HELD_STREAMS)
            run_unit("known", d, raw, ~held, held, a.epochs)
            del d, raw
        d, raw = load_joined(COV_CACHE, RAW_CACHE)
        for h in np.unique(d["subject"]):
            run_unit(f"subject_{h}", d, raw, d["subject"] != h, d["subject"] == h, a.epochs)
    score()


if __name__ == "__main__":
    main()
