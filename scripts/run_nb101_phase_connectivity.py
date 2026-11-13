"""NB-101: phase-connectivity branch (amplitude-free phase locking) as a fourth NB-087 fusion member.

Input: outputs/NB-101/feat_{feature}.npz from scripts/build_nb101_feature_cache.py (one SPD matrix per
window per band).  The covbal pipeline is reused unchanged (as NB-095 reproduces it): matrix log ->
featurize (causal per-session re-centering on the source reference, run_nb040 session_features) ->
standardise on training windows -> LogisticRegression(C 1e-3, max_iter 500) with subject-balanced
weights.  Units are the NB-095 JOBS (8 LOSO folds, then P04/P10 later sessions).

Scoring (per unit, cell-mean balanced accuracy; reference NB-087 = equalise(0.4 cb + 0.1 ms + 0.5 nets)):
  1. new branch alone vs covbal alone;  feasibility bar: alone >= 0.40 LOSO, else stop the branch;
  2. error overlap vs NB-087 (right where NB-087 wrong / wrong where NB-087 right);
  3. PRIMARY (gate): equalise(0.3 cb + 0.1 new + 0.1 ms + 0.5 nets), feature phase_re;
  4. sensitivity: 0.2 cb + 0.2 new; with NB-102 present, 0.3 cb + 0.05 NB-101 + 0.05 NB-102.
Gate (paired, pass if either): A LOSO >= +0.02 with >= 5/8 up and known >= -0.01;
                               B LOSO >= -0.01 and known >= +0.02 with >= 3/4 up.
CPU (4 threads).  Resumable, one npz per unit in outputs/NB-101/<feature>/, written atomically.
RAM: phase_re about 1 GB; phase_reim (82 x 82) about 3.5-4 GB.
"""
import argparse, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean, featurize, log_cov_all  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb085_cell_diagnostic import meta, units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN, proba  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
FEAT = O / "NB-101"
OUT = O / "NB-101"
PARTNER = O / "NB-102/delay"            # NB-102 primary branch, used only for the joint sensitivity row
PRIMARY = "phase_re"
FEATURES = ("phase_re", "phase_reim")
N0 = 30


def load_feat(feature, splits):
    z = np.load(FEAT / f"feat_{feature}.npz"); keep = np.isin(z["split"], splits)
    d = {n: z[n][keep] for n in ("y", "subject", "stream", "context", "onset", "run")}
    F = z["feat"][keep]; m = meta(splits)
    for n in ("y", "subject", "stream", "run"):
        assert np.array_equal(d[n], m[n]), f"{feature} {splits}: {n} order differs from the NB-085 meta"
    assert np.allclose(d["onset"], m["onset"]), f"{feature} {splits}: onset order differs"
    return d, F


def run_unit(feature, scope, name, splits, subj, cache, un, out_dir):
    path = out_dir / f"{name}.npz"
    if path.exists():
        print("skip", feature, name, flush=True); return
    t0 = time.time()
    if (feature, splits) not in cache:
        cache.clear(); d, F = load_feat(feature, splits); cache[(feature, splits)] = (d, F, log_cov_all(F))
        print(f"  loaded {feature} {splits}: {F.shape}, matrix logs {time.time() - t0:.0f}s", flush=True)
    d, F, logc_np = cache[(feature, splits)]
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13))
    train = ~held
    logc = torch.as_tensor(logc_np, dtype=torch.float64); cov = torch.as_tensor(F, dtype=torch.float64)
    X = featurize(logc, cov, d["stream"], logc[train].mean(0), np.unique(d["stream"]), None)[0]
    del logc, cov
    t1 = time.time()
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X = (X - mu) / sd
    h = LogisticRegression(C=1e-3, max_iter=500).fit(X[train], d["y"][train], sample_weight=group_weights(d["subject"][train]))
    p = proba(h, X[held]); yh = d["y"][held]
    us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
    assert np.array_equal(np.concatenate([u[2] for u in us]), yh), f"{name}: order mismatch with units()"
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, p=p, y=yh, stream=d["stream"][held], n_iter=h.n_iter_)
    os.replace(tmp, path)
    print(f"done {feature} {name}: features {t1 - t0:.0f}s, fit {time.time() - t1:.0f}s (n_iter {int(h.n_iter_.max())}), "
          f"dim {X.shape[1]}", flush=True)


def gate_line(label, lo, kn):
    a = lo[0] >= 0.02 and lo[1] >= 5 and kn[0] >= -0.01
    b = lo[0] >= -0.01 and kn[0] >= 0.02 and kn[1] >= 3
    return (f"{label}: LOSO {lo[0]:+.4f} up {lo[1]}/{lo[2]}, known {kn[0]:+.4f} up {kn[1]}/{kn[2]}"
            f" -> A {'pass' if a else 'fail'}, B {'pass' if b else 'fail'} -> {'PASS' if a or b else 'FAIL'}")


def score(un, features=FEATURES, out=OUT, primary=PRIMARY, partner=PARTNER, tag="nb101"):
    rows = []
    for feature in features:
        for scope, name, *_ in JOBS:
            p = out / feature / f"{name}.npz"
            if not p.exists(): continue
            z = np.load(p); us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
            assert np.array_equal(z["y"], np.concatenate([u[2] for u in us])), f"{feature} {name}: order mismatch"
            pp = partner / f"{name}.npz"; zp = np.load(pp)["p"] if pp.exists() else None
            for u in us:
                _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
                new = z["p"][sl]; cb, ms, nets = br["covbal"], br["ms"], br["nets"]
                fuse = lambda q: equalise(q, st, 1.0, N0, False)
                ref = fuse(0.4 * cb + 0.1 * ms + 0.5 * nets)
                assert np.allclose(ref, fuse(br["H"]))
                sc = lambda q: cell_mean(y, q.argmax(1), st, ctx)
                ref_right, new_right = ref.argmax(1) == y, new.argmax(1) == y
                V = {"NB-087": sc(ref), "alone": sc(new), "covbal alone": sc(cb),
                     "fusion 0.3cb+0.1new (primary)": sc(fuse(0.3 * cb + 0.1 * new + 0.1 * ms + 0.5 * nets)),
                     "fusion 0.2cb+0.2new": sc(fuse(0.2 * cb + 0.2 * new + 0.1 * ms + 0.5 * nets)),
                     "right where NB-087 wrong": np.mean(new_right & ~ref_right),
                     "wrong where NB-087 right": np.mean(~new_right & ref_right)}
                if zp is not None:
                    V["fusion 0.3cb+0.05new+0.05partner"] = sc(fuse(0.3 * cb + 0.05 * new + 0.05 * zp[sl] + 0.1 * ms + 0.5 * nets))
                for v, s in V.items():
                    rows.append(dict(feature=feature, scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows)
    if r.empty:
        print("nothing to score yet"); return
    tmp = out / f"results_{tag}.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, out / f"results_{tag}.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    for feature in r.feature.unique():
        g = r[r.feature == feature]; gate = {}
        print(f"\n######## {feature}{' (PRIMARY)' if feature == primary else ' (sensitivity, not promotable)'}")
        for scope in ("loso", "known"):
            t = g[g.scope == scope].pivot(index="unit", columns="variant", values="score")
            if t.empty: continue
            print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string())
            da = t["alone"] - t["covbal alone"]
            print(f"  alone {t['alone'].mean():.4f} vs covbal alone {t['covbal alone'].mean():.4f} ({da.mean():+.4f}, up {(da > 0).sum()}/{len(da)});"
                  f" right-where-NB-087-wrong {t['right where NB-087 wrong'].mean():.3f}, wrong-where-NB-087-right {t['wrong where NB-087 right'].mean():.3f}")
            if scope == "loso" and t["alone"].mean() < 0.40:
                print(f"  FEASIBILITY: alone {t['alone'].mean():.4f} < 0.40 LOSO -> stop this branch (fusion rows still shown)")
            for v in [c for c in t.columns if c.startswith("fusion")]:
                dd = t[v] - t["NB-087"]
                print(f"  {v:36s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {(dd > 0).sum()}/{len(dd)}")
                gate.setdefault(v, {})[scope] = (dd.mean(), int((dd > 0).sum()), len(dd))
        for v, gs in gate.items():
            if len(gs) == 2:
                label = ("GATE" if feature == primary and v.endswith("(primary)") else "sensitivity") + f" [{feature} | {v}]"
                print(gate_line(label, gs["loso"], gs["known"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature", default=PRIMARY, choices=FEATURES)
    ap.add_argument("--only", default=None, help="one unit name, e.g. S0 (timing run) or known")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(); un = {u[1]: u for u in units()}
    if not a.score_only:
        out_dir = OUT / a.feature; out_dir.mkdir(parents=True, exist_ok=True); cache = {}
        for scope, name, splits, subj in JOBS:
            if a.only is None or a.only == name:
                run_unit(a.feature, scope, name, splits, subj, cache, un, out_dir)
    score(un)


if __name__ == "__main__":
    main()
