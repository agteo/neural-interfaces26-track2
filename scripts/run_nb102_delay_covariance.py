"""NB-102: time-delay (augmented) covariance branch as a fourth NB-087 fusion member.

Input: outputs/NB-101/feat_{delay,delay_lag1}.npz from scripts/build_nb101_feature_cache.py: per window
and band, the OAS covariance (cache estimator) of [x(t); x(t + lag)], 82 x 82.  Lags per band (quarter
period of the band centre at 120 Hz, min 1): 12, 5, 3, 2, 1, 1, 1.  The off-diagonal block holds lagged
cross-channel coupling weighted by amplitude (the amplitude-weighted counterpart of NB-101).

Branch: the covbal pipeline unchanged (as NB-101 / NB-095): matrix log -> featurize (causal per-session
re-centering on the source reference) -> standardise -> LogisticRegression(C 1e-3, max_iter 500) with
subject-balanced weights.  Feature dimension 7 x 3403 = 23,821.

Variants:  delay (PRIMARY, all 7 bands);  delay_lag1 (lag 1 in every band);  delay_b5 (bands 1 to 5).
Scoring as NB-101 (run_nb101_phase_connectivity.score): alone vs covbal (feasibility bar 0.40 LOSO),
error overlap vs NB-087, PRIMARY fusion equalise(0.3 cb + 0.1 new + 0.1 ms + 0.5 nets), sensitivity
0.2 cb + 0.2 new, and the joint row 0.3 cb + 0.05 NB-102 + 0.05 NB-101 (phase_re, already run).
Gate (paired, pass if either): A LOSO >= +0.02 with >= 5/8 up and known >= -0.01;
                               B LOSO >= -0.01 and known >= +0.02 with >= 3/4 up.
CPU (4 threads).  Resumable, one npz per unit in outputs/NB-102/<variant>/, atomic.
RAM about 4.5 GB peak (82 x 82 x 7 matrices as float64 tensors plus 23,821-dim features).
"""
import argparse, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import featurize, log_cov_all  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN, proba  # noqa: E402
from run_nb101_phase_connectivity import load_feat, score  # noqa: E402

torch.set_num_threads(4)
O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-102"
PARTNER = O / "NB-101/phase_re"
PRIMARY = "delay"
VARIANTS = {"delay": ("delay", slice(None)), "delay_lag1": ("delay_lag1", slice(None)), "delay_b5": ("delay", slice(0, 5))}


def run_unit(variant, scope, name, splits, subj, cache, un, out_dir, C=1e-3):
    path = out_dir / f"{name}.npz"
    if path.exists():
        print("skip", variant, name, flush=True); return
    t0 = time.time(); feature, bands = VARIANTS[variant]
    if (variant, splits) not in cache:
        cache.clear()
        d, F = load_feat(feature, splits); F = np.ascontiguousarray(F[:, bands])
        cache[(variant, splits)] = (d, F, log_cov_all(F))
        print(f"  loaded {variant} {splits}: {F.shape}, matrix logs {time.time() - t0:.0f}s", flush=True)
    d, F, logc_np = cache[(variant, splits)]
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13))
    train = ~held
    logc = torch.as_tensor(logc_np, dtype=torch.float64); cov = torch.as_tensor(F, dtype=torch.float64)
    X = featurize(logc, cov, d["stream"], logc[train].mean(0), np.unique(d["stream"]), None)[0]
    del logc, cov
    t1 = time.time()
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X -= mu; X /= sd
    h = LogisticRegression(C=C, max_iter=500).fit(X[train], d["y"][train], sample_weight=group_weights(d["subject"][train]))
    p = proba(h, X[held]); yh = d["y"][held]; del X
    us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
    assert np.array_equal(np.concatenate([u[2] for u in us]), yh), f"{name}: order mismatch with units()"
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, p=p, y=yh, stream=d["stream"][held], n_iter=h.n_iter_)
    os.replace(tmp, path)
    print(f"done {variant} {name}: features {t1 - t0:.0f}s, fit {time.time() - t1:.0f}s (n_iter {int(h.n_iter_.max())}), "
          f"dim {len(mu)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=PRIMARY, choices=tuple(VARIANTS))
    ap.add_argument("--only", default=None, help="one unit name, e.g. S0 (timing run) or known")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(); un = {u[1]: u for u in units()}
    if not a.score_only:
        out_dir = OUT / a.variant; out_dir.mkdir(parents=True, exist_ok=True); cache = {}
        for scope, name, splits, subj in JOBS:
            if a.only is None or a.only == name:
                run_unit(a.variant, scope, name, splits, subj, cache, un, out_dir)
    score(un, features=tuple(VARIANTS), out=OUT, primary=PRIMARY, partner=PARTNER, tag="nb102")


if __name__ == "__main__":
    main()
