"""NB-093: train the six BatchNorm families of hybrid H with session-specific BatchNorm statistics.

Causal AdaBN (NB-083) re-normalises each BatchNorm layer with the test session's own statistics, but the
nets were trained with batches mixed across subjects and sessions, so they never learned features under
that normalisation.  It helped known participants' later sessions (+0.039) and was neutral on unseen
subjects.  NB-093 makes training match test time: every mini-batch is drawn from ONE training session
(stream), so BatchNorm in train mode normalises with that session's statistics (domain-specific
BatchNorm; cf. Kobler et al. 2022, SPDDSMBN).  The running statistics then average per-session
statistics and serve as the AdaBN prior at test, unchanged from NB-087.

Everything else as NB-083: units (known configuration: P04/P10 sessions 2/3 held out; the eight LOSO
folds), sh / shB / fb on raw and causally aligned input, three seeds, 45 epochs, lr 1e-3, NB-065/067
weight decay, NB-083 seed formula, subject-balanced loss weights.  Batches: each epoch, every training
stream's windows are shuffled and split into near-equal chunks of about 64 (np.array_split, so none is
tiny); chunk order is shuffled across streams.

Held-out probabilities with causal AdaBN n0 = 30 ({key}_adabn30) and plain ({key}).  Scoring as NB-087
runs (0.40 covbal + 0.10 ms/msa + 0.50 nets, then prior equalisation gamma 1, n0 30) against the NB-087
configuration from the saved NB-083 nets.

Pre-declared gate (paired per unit; pass if either holds):
  A (unseen-subject): LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
  B (session-shift):  LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.

Resumable: one checkpoint per net in outputs/NB-093/parts, one npz per unit, written atomically.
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
OUT = O / "NB-093"
FAMS = ("sh", "sha", "shB", "shBa", "fb", "fba")
SESSION = {4: "P04 s2", 5: "P04 s3", 12: "P10 s2", 13: "P10 s3"}
m3 = lambda z, k, suf="": np.mean([z[f"{k}{i}{suf}"] for i in range(3)], 0)


def session_batches(stream, batch, rng):
    """One epoch of index batches, each drawn from a single stream, in shuffled order."""
    out = []
    for s in np.unique(stream):
        idx = rng.permutation(np.flatnonzero(stream == s))
        out.extend(np.array_split(idx, max(1, round(len(idx) / batch))))
    return [out[i] for i in rng.permutation(len(out))]


def train_session_bn_net(cls, wd, seed, x, y, w, stream, epochs, lr, batch):
    """As NB-079 train_net, but every mini-batch comes from one session (session-specific BN stats)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = make(cls, x[:2], dev)
    xt = torch.from_numpy(x); yt = torch.from_numpy(y.astype(np.int64)); wt = torch.from_numpy(w.astype(np.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    model.train()
    for _ in range(epochs):
        for b in session_batches(stream, batch, rng):
            b = torch.from_numpy(b)
            loss = (nn.functional.cross_entropy(model(xt[b].to(dev)), yt[b].to(dev), reduction="none") * wt[b].to(dev)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def run_unit(name, d, raw, train_mask, held_mask, epochs):
    path = OUT / f"probs_{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    parts = OUT / "parts"; parts.mkdir(parents=True, exist_ok=True)
    aligned = causal_align(raw, d["stream"], window_cov(raw.astype(np.float64))[train_mask].mean(0))
    w_tr = group_weights(d["subject"][train_mask]); y_tr = d["y"][train_mask]; st_tr = d["stream"][train_mask]
    st_held = d["stream"][held_mask]
    res = dict(y=d["y"][held_mask], stream=st_held, context=d["context"][held_mask])
    print(f"{name}: {train_mask.sum()} training windows in {len(np.unique(st_tr))} sessions", flush=True)
    for suffix, x in (("", raw), ("a", aligned)):
        x_tr = np.ascontiguousarray(x[train_mask])
        for fam, (cls, wd, base) in FAMILIES.items():
            for i, off in enumerate(SEED_OFFSETS):
                key = f"{fam}{suffix}{i}"; part = parts / f"{name}_{key}.pt"
                if part.exists():
                    state = torch.load(part, map_location="cpu", weights_only=True)
                else:
                    seed = base + off + (0 if suffix else 50) + sum(map(ord, name)) % 97
                    state = train_session_bn_net(cls, wd, seed, x_tr, y_tr, w_tr, st_tr, epochs, 1e-3, 64)
                    tmp = part.with_suffix(".tmp"); torch.save(state, tmp); os.replace(tmp, part)
                model = make(cls, x[:2], dev); model.load_state_dict(state); model.eval()
                res[key] = predict(cls, state, x[held_mask], dev)
                res[f"{key}_adabn30"] = adabn_predict(model, x[held_mask], st_held, 30.0)
                print(name, key, flush=True)
        del x_tr
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
    print("done", name, flush=True)


def score():
    rows = []; ref, new = "NB-087 config (NB-083 nets)", "NB-093 session-BN nets"

    def add(scope, unit, y, st, ctx, cb, ms, msa, z83, z, m=slice(None)):
        H = lambda nets: 0.4 * cb + 0.1 * (ms + msa) / 2 + 0.5 * nets
        sc = lambda p: cell_mean(y, equalise(p, st, 1.0, 30, False).argmax(1), st, ctx)
        nets = lambda zz, suf: np.mean([m3(zz, f, suf)[m] for f in FAMS], 0)
        r, n, n_plain = nets(z83, "_adabn30"), nets(z, "_adabn30"), nets(z, "")
        rows.extend([dict(scope=scope, unit=unit, variant=ref, score=sc(H(r))),
                     dict(scope=scope, unit=unit, variant=new, score=sc(H(n))),
                     dict(scope=scope, unit=unit, variant="NB-093 without AdaBN", score=sc(H(n_plain))),
                     dict(scope=scope, unit=unit, variant="nets only, ref", score=cell_mean(y, r.argmax(1), st, ctx)),
                     dict(scope=scope, unit=unit, variant="nets only, NB-093", score=cell_mean(y, n.argmax(1), st, ctx))])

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
    r = pd.DataFrame(rows); tmp = OUT / "results_nb093.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb093.csv")
    pd.set_option("display.width", 220); gate = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if t.empty: continue
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string()); print("\nmean:"); print(t.mean().round(4).to_string())
        for v, base in ((new, ref), ("NB-093 without AdaBN", ref), ("nets only, NB-093", "nets only, ref")):
            dd = t[v] - t[base]
            print(f"  {v} vs {base}: {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {(dd > 0).sum()}/{len(dd)}")
            if v == new:
                gate[scope] = (dd.mean(), int((dd > 0).sum()), len(dd))
    if len(gate) == 2:
        lo, kn = gate["loso"], gate["known"]
        a = lo[0] >= 0.02 and lo[1] >= 5 and kn[0] >= -0.01
        b = lo[0] >= -0.01 and kn[0] >= 0.02 and kn[1] >= 3
        print(f"\nGATE: LOSO {lo[0]:+.4f} up {lo[1]}/{lo[2]}, known {kn[0]:+.4f} up {kn[1]}/{kn[2]}"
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
