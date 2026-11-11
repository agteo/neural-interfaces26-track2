"""NB-097b (analysis only): upper bound for adapting the nets' final linear layer per session.

NB-095b showed session adaptation works in a rich feature space (covbal tangent features) and not on
the three fused probabilities.  The nets (50% of the fusion) only get AdaBN.  Here, for each of the 18
NB-093 nets (six BatchNorm families x 3 seeds, saved checkpoints in outputs/NB-093/parts), we take the
input of the final linear layer under causal AdaBN (n0 30, per stream, training streams too) and
fine-tune ONLY that layer, starting from the trained weights, on the source windows (subject-balanced
weights) plus the first chronological half A of each held stream; scored on the second half B, nets
alone and inside the NB-087 fusion.  As NB-095b, but for the nets.

Variants (A weighted as W training subjects, split equally across classes):
  W0          source only (control: the fine-tuning procedure itself must not move the score);
  true_W3     A with TRUE labels (upper bound);
  true_W10    A with TRUE labels, heavier (upper bound);
  pseudo_W3   A's top-50% confident windows per class of the unadapted NB-087 output (label-free).
Also: fusion with both nets (true_W3) and covbal adapted with true labels (NB-095b p_true_W3), the
joint upper bound; and with both pseudo-label versions (NB-095b p_pseudo_W3).
Fine-tuning: full batch, Adam lr 3e-3, L2-SP anchor to the trained weights (lam, steps chosen by
--calibrate on S1: |W0 drift| <= 0.005, then largest true_W3 gain; pseudo-labels not used).
The first version (AdamW weight decay, 300 steps) failed its own control on S1 (W0 -0.046).

Check: features through the unchanged head reproduce the saved NB-093 AdaBN-30 probabilities.
Reference: the NB-087 configuration built with the NB-093 nets (these are the nets adapted here).
Not causal within A (labels/confidences of the whole first half); it is a bound, like NB-095b.
GPU if available (small), else CPU.  Resumable: one npz per unit in outputs/NB-097b, atomic.
"""
import argparse, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS  # noqa: E402
from run_nb067_bandpower_diversity_cv import FBNet, znorm  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402
from run_nb079_known_participant_specialists import HELD_STREAMS, RAW_CACHE as RAW_ALL, load_all, make  # noqa: E402
from run_nb083_adabn_full_hybrid import FAMILIES, causal_bn  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-097b"
PARTS = O / "NB-093/parts"
KNOWN = ("P04 s2", "P04 s3", "P10 s2", "P10 s3")
N0, LR = 30.0, 3e-3
CFG = {"lam": None, "steps": None}   # L2-SP anchor strength and steps; set by --lam/--steps (chosen by --calibrate)
VARIANTS = {"W0": (0.0, None), "true_W3": (3.0, "true"), "true_W10": (10.0, "true"), "pseudo_W3": (3.0, "pseudo")}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def adabn_features(model, x, stream):
    """Input of model.head under causal AdaBN (n0 30) per stream, as run_nb083 adabn_predict."""
    out = None
    with torch.no_grad():
        for s in np.unique(stream):
            idx = np.flatnonzero(stream == s)
            xs = torch.cat([znorm(torch.from_numpy(x[idx[i:i + 128]]).to(dev))[:, None] for i in range(0, len(idx), 128)])
            if isinstance(model, FBNet):
                h = causal_bn(model.temporal(xs), model.bn1, N0)
                h = causal_bn(model.spatial(h), model.bn2, N0).squeeze(2)
                t = h.shape[-1] // model.chunks * model.chunks
                v = h[..., :t].reshape(h.shape[0], h.shape[1], model.chunks, -1).pow(2).mean(-1)
                f = torch.log(v.clamp_min(1e-6)).flatten(1)
            else:
                h = causal_bn(model.spatial(model.temporal(xs)), model.bn, N0)
                f = torch.log(model.pool(h ** 2).clamp_min(1e-6)).flatten(1)
            if out is None:
                out = np.empty((len(x), f.shape[1]), np.float32)
            out[idx] = f.cpu().numpy()
            del xs, h, f
    return out


def finetune_head(head, wd, F, y, w):
    lin = nn.Linear(head.in_features, 3).to(dev)
    lin.load_state_dict(head.state_dict())
    Ft = torch.from_numpy(F).to(dev); yt = torch.from_numpy(y.astype(np.int64)).to(dev); wt = torch.from_numpy(w.astype(np.float32)).to(dev)
    wt = wt / wt.sum()
    theta0 = [q.detach().clone() for q in lin.parameters()]
    opt = torch.optim.Adam(lin.parameters(), lr=LR)
    for _ in range(CFG["steps"]):
        loss = (nn.functional.cross_entropy(lin(Ft), yt, reduction="none") * wt).sum()
        loss = loss + CFG["lam"] * sum(((q - q0) ** 2).sum() for q, q0 in zip(lin.parameters(), theta0))   # L2-SP
        opt.zero_grad(); loss.backward(); opt.step()
    return lin


def head_proba(lin, F):
    with torch.no_grad():
        return torch.softmax(lin(torch.from_numpy(F).to(dev)), 1).cpu().numpy()


def balanced_a_weights(ya, total):
    counts = np.bincount(ya, minlength=3)
    return total / 3.0 / counts[ya]


def run_unit(scope, name, d, raw, train, held, un):
    path = OUT / f"{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    t0 = time.time()
    us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
    yh, sh = d["y"][held], d["stream"][held]
    assert np.array_equal(np.concatenate([u[2] for u in us]), yh), f"{name}: order mismatch"
    q87 = np.concatenate([equalise(u[6]["H"], u[3], 1.0, 30, False) for u in us])
    z93 = np.load(O / f"NB-093/probs_{name if scope == 'known' else 'subject_' + name[1:]}.npz")
    # first / second half of each held stream; A labels per variant
    isA = np.zeros(len(yh), bool)
    for s in np.unique(sh):
        i = np.flatnonzero(sh == s); isA[i[: len(i) // 2]] = True
    pl = q87.argmax(1); conf = q87.max(1); keep_p = np.zeros(len(yh), bool)
    for s in np.unique(sh):
        for c in range(3):
            m = np.flatnonzero((sh == s) & isA & (pl == c))
            if len(m): keep_p[m] = conf[m] >= np.median(conf[m])
    ytr = d["y"][train]; wtr = group_weights(d["subject"][train]); subj_w = wtr.sum() / len(np.unique(d["subject"][train]))
    aligned = causal_align(raw, d["stream"], window_cov(raw.astype(np.float64))[train].mean(0))
    res = {"y": yh, "stream": sh, "isA": isA}
    acc = {v: np.zeros((len(yh), 3)) for v in ["base"] + list(VARIANTS)}
    for suffix, x in (("", raw), ("a", aligned)):
        for fam, (cls, wd, _) in FAMILIES.items():
            for i, _off in enumerate(SEED_OFFSETS):
                key = f"{fam}{suffix}{i}"
                state = torch.load(PARTS / f"{name if scope == 'known' else 'subject_' + name[1:]}_{key}.pt", map_location="cpu", weights_only=True)
                model = make(cls, x[:2], dev); model.load_state_dict(state); model.eval()
                Ftr = adabn_features(model, x[train], d["stream"][train]); Fh = adabn_features(model, x[held], sh)
                base = head_proba(model.head, Fh)
                assert np.abs(base - z93[f"{key}_adabn30"]).max() < 1e-4, f"{name} {key}: AdaBN probabilities not reproduced"
                acc["base"] += base
                for s in np.unique(sh):
                    iA = np.flatnonzero((sh == s) & isA); iB = np.flatnonzero((sh == s) & ~isA)
                    for v, (W, lab) in VARIANTS.items():
                        if lab is None:
                            F, yy, ww = Ftr, ytr, wtr
                        else:
                            sel = iA if lab == "true" else iA[keep_p[iA]]
                            ya = yh[sel] if lab == "true" else pl[sel]
                            F = np.vstack([Ftr, Fh[sel]]); yy = np.concatenate([ytr, ya])
                            ww = np.concatenate([wtr, balanced_a_weights(ya, W * subj_w)])
                        lin = finetune_head(model.head, wd, F, yy, ww)
                        acc[v][iB] += head_proba(lin, Fh[iB])
                    # A rows keep the base probabilities in every variant
                    for v in VARIANTS:
                        acc[v][iA] += base[iA]
                del model, Ftr, Fh
                print(f"  {name} {key} {time.time() - t0:.0f}s", flush=True)
    for v, a in acc.items():
        res[f"nets_{v}"] = a / 18.0
    res["lam"], res["steps"] = CFG["lam"], CFG["steps"]
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
    print("done", name, f"{time.time() - t0:.0f}s", flush=True)


CAL_GRID = [(lam, steps) for lam in (0.0, 1e-3, 1e-2, 1e-1, 1.0) for steps in (50, 300)]


def calibrate(d, raw, train, held, un):
    """S1 only: W0 drift and true_W3 gain (nets only, second half) per (lam, steps).  Rule: among settings
    with |W0 drift| <= 0.005, take the largest true_W3 gain.  Pseudo-labels are not used."""
    u = un["S1"]; _, unit, y, st, ctx, run, br = u
    yh, sh = d["y"][held], d["stream"][held]; assert np.array_equal(yh, y)
    isA = np.zeros(len(yh), bool)
    for s in np.unique(sh):
        i = np.flatnonzero(sh == s); isA[i[: len(i) // 2]] = True
    ytr = d["y"][train]; wtr = group_weights(d["subject"][train]); subj_w = wtr.sum() / len(np.unique(d["subject"][train]))
    aligned = causal_align(raw, d["stream"], window_cov(raw.astype(np.float64))[train].mean(0))
    acc = {k: np.zeros((len(yh), 3)) for k in ["base"] + [f"{v}|{c}" for c in CAL_GRID for v in ("W0", "true_W3")]}
    for suffix, x in (("", raw), ("a", aligned)):
        for fam, (cls, wd, _) in FAMILIES.items():
            for i in range(3):
                key = f"{fam}{suffix}{i}"
                state = torch.load(PARTS / f"subject_1_{key}.pt", map_location="cpu", weights_only=True)
                model = make(cls, x[:2], dev); model.load_state_dict(state); model.eval()
                Ftr = adabn_features(model, x[train], d["stream"][train]); Fh = adabn_features(model, x[held], sh)
                base = head_proba(model.head, Fh); acc["base"] += base
                for c in CAL_GRID:
                    CFG["lam"], CFG["steps"] = c
                    for v in ("W0", "true_W3"):
                        p = base.copy()
                        for s in np.unique(sh):
                            iA = np.flatnonzero((sh == s) & isA); iB = np.flatnonzero((sh == s) & ~isA)
                            if v == "W0":
                                F, yy, ww = Ftr, ytr, wtr
                            else:
                                F = np.vstack([Ftr, Fh[iA]]); yy = np.concatenate([ytr, yh[iA]])
                                ww = np.concatenate([wtr, balanced_a_weights(yh[iA], 3.0 * subj_w)])
                            p[iB] = head_proba(finetune_head(model.head, wd, F, yy, ww), Fh[iB])
                        acc[f"{v}|{c}"] += p
                print("  calibrate", key, flush=True)
    B = ~isA; sc = lambda q: cell_mean(y[B], q[B].argmax(1), st[B], ctx[B]); b0 = sc(acc["base"])
    rows = [dict(lam=c[0], steps=c[1], W0_drift=sc(acc[f"W0|{c}"]) - b0, true_W3_gain=sc(acc[f"true_W3|{c}"]) - b0) for c in CAL_GRID]
    r = pd.DataFrame(rows); r.to_csv(OUT / "calibration_S1.csv", index=False); print(r.round(4).to_string(index=False))
    ok = r[r.W0_drift.abs() <= 0.005]
    if ok.empty:
        print("\nno setting keeps the W0 control within 0.005: stop, the head cannot be fine-tuned safely")
    else:
        best = ok.sort_values("true_W3_gain", ascending=False).iloc[0]
        print(f"\nchosen: --lam {best.lam:g} --steps {int(best.steps)} (W0 drift {best.W0_drift:+.4f}, true_W3 gain {best.true_W3_gain:+.4f})")


def score(un):
    rows = []
    for scope, name in [("loso", f"S{h}") for h in (0, 1, 2, 4, 5, 6, 7, 9)] + [("known", "known")]:
        p = OUT / f"{name}.npz"
        if not p.exists(): continue
        z = np.load(p); zb = np.load(O / f"NB-095b/{name}.npz")
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        for u in us:
            _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
            assert np.array_equal(z["y"][sl], y) and np.array_equal(zb["y"][sl], y)
            B = ~z["isA"][sl]; assert np.array_equal(B, zb["isB"][sl])
            scB = lambda q: cell_mean(y[B], q[B].argmax(1), st[B], ctx[B])
            fused = lambda cb, nets: equalise(0.4 * cb + 0.1 * br["ms"] + 0.5 * nets, st, 1.0, 30, False)
            add = lambda v, s: rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
            add("fused NB-087 config (NB-093 nets)", scB(fused(br["covbal"], z["nets_base"][sl])))
            add("nets only, base", scB(z["nets_base"][sl]))
            for v in VARIANTS:
                add(f"nets only, {v}", scB(z[f"nets_{v}"][sl]))
                add(f"fused, nets {v}", scB(fused(br["covbal"], z[f"nets_{v}"][sl])))
            add("fused, covbal true_W3 (NB-095b)", scB(fused(zb["p_true_W3"][sl], z["nets_base"][sl])))
            add("fused, covbal pseudo_W3 (NB-095b)", scB(fused(zb["p_pseudo_W3"][sl], z["nets_base"][sl])))
            add("fused, both true_W3", scB(fused(zb["p_true_W3"][sl], z["nets_true_W3"][sl])))
            add("fused, both pseudo_W3", scB(fused(zb["p_pseudo_W3"][sl], z["nets_pseudo_W3"][sl])))
    r = pd.DataFrame(rows); tmp = OUT / "results_nb097b.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb097b.csv")
    pd.set_option("display.width", 220)
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if t.empty: continue
        print(f"\n== {scope} (n = {len(t)}), second halves ==")
        for v in t.columns:
            base = "nets only, base" if v.startswith("nets only") else "fused NB-087 config (NB-093 nets)"
            if v == base: print(f"  {v:36s} mean {t[v].mean():.4f}"); continue
            dd = t[v] - t[base]
            print(f"  {v:36s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {(dd > 0).sum()}/{len(dd)}   vs {base}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--score-only", action="store_true"); ap.add_argument("--only", default=None)
    ap.add_argument("--calibrate", action="store_true"); ap.add_argument("--lam", type=float); ap.add_argument("--steps", type=int)
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    un = {u[1]: u for u in units()}
    if a.calibrate:
        d, raw = load_joined(COV_CACHE, RAW_CACHE)
        calibrate(d, raw, d["subject"] != 1, d["subject"] == 1, un); return
    if not a.score_only:
        assert a.lam is not None and a.steps is not None, "pass --lam and --steps (from --calibrate)"
        CFG["lam"], CFG["steps"] = a.lam, a.steps
        if a.only in (None, "known"):
            d, raw = load_all(COV_CACHE, RAW_ALL); held = np.isin(d["stream"], HELD_STREAMS)
            run_unit("known", "known", d, raw, ~held, held, un); del d, raw
        d, raw = load_joined(COV_CACHE, RAW_CACHE)
        for h in np.unique(d["subject"]):
            if a.only in (None, f"S{h}"):
                run_unit("loso", f"S{h}", d, raw, d["subject"] != h, d["subject"] == h, un)
    score(un)


if __name__ == "__main__":
    main()
