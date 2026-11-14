"""NB-103 package: final fit of the delay-covariance head and weights.pt for submissions/NB-103-delay-adabn-prior.

Fits the package's own covariance module (SessionRecenteredOASLogCov with [x(t); x(t + lag)] embedding,
from the package's submission.py) exactly as run_nb039_offline_fit.py fitted the NB-037/074 head:
all 10 public subjects (2,655 windows; no public held-out data remains), m_train = mean matrix log over
all windows, acquisition-order replay through the module's own _step (reset per stream), standardiser,
LogisticRegression(C 1e-3, max_iter 500) with subject-balanced weights.  The nets and the alignment prior
are copied unchanged from the NB-087 weights.pt.

Checks before saving (abort on failure):
  1. the package's band_covariances on raw windows reproduce the cached NB-102 features (feat_delay.npz)
     to a relative error < 1e-4 (64 windows of every stream);
  2. the package's _step features equal the offline NB-102 pipeline (run_nb040 featurize with the same
     m_train) on two whole streams, max |diff| < 1e-6;
  3. nets and align_prior in the new weights.pt are bit-identical to NB-087's.
CPU, about 3 GB RAM, a few minutes.  Writes weights.pt atomically; skips if it exists (use --force).
"""
import argparse, hashlib, importlib.util, os, sys, time, types
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import featurize  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb079_known_participant_specialists import COV_CACHE, RAW_CACHE, load_all  # noqa: E402

PKG = ROOT / "submissions/NB-103-delay-adabn-prior"
REF_PKG = ROOT / "submissions/NB-087-hybrid-adabn-prior"
FEAT = ROOT / "tracks/bci_decoding/outputs/NB-101/feat_delay.npz"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()


def load_submission():
    if "benchmark_utils.base_solver" not in sys.modules:   # as run_nb039: only the model classes are needed
        try:
            import benchmark_utils.base_solver  # noqa: F401
        except ImportError:
            pkg = sys.modules.setdefault("benchmark_utils", types.ModuleType("benchmark_utils"))
            bs = types.ModuleType("benchmark_utils.base_solver"); bs.CompetSolver = object
            sys.modules["benchmark_utils.base_solver"] = bs; pkg.base_solver = bs
    spec = importlib.util.spec_from_file_location("nb103_submission", PKG / "submission.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    out = PKG / "weights.pt"
    if out.exists() and not a.force:
        print("exists:", out, "(use --force to refit)"); return
    t0 = time.time(); sub = load_submission()

    d, raw = load_all(COV_CACHE, RAW_CACHE)                  # all splits, (stream, run, onset) order
    z = np.load(FEAT)
    for n in ("y", "subject", "stream", "run"):
        assert np.array_equal(z[n], d[n]), f"feature cache order differs in {n}"
    covs = torch.as_tensor(z["feat"], dtype=torch.float64); del z
    n = len(d["y"])
    print(f"windows {n}, subjects {sorted(set(d['subject'].tolist()))}, streams {len(np.unique(d['stream']))}", flush=True)

    model = sub.SessionRecenteredOASLogCov(n_chans=41, n_times=480, n_classes=3, sfreq=120.0, device="cpu")

    # check 1: package covariances == cached NB-102 features
    worst = 0.0
    for s in np.unique(d["stream"]):
        idx = np.flatnonzero(d["stream"] == s)[:64]
        with torch.inference_mode():
            pc = model.band_covariances(raw[idx])
        worst = max(worst, float((pc - covs[idx]).abs().max() / covs[idx].abs().max()))
    print(f"check 1: package delay covariances vs cache, max relative error {worst:.2e}", flush=True)
    assert worst < 1e-4, "package covariances do not reproduce the NB-102 features"

    with torch.inference_mode():
        logs = torch.cat([sub._eig_apply(covs[i:i + 128], torch.log) for i in range(0, n, 128)])
    model.m_train.copy_(logs.mean(0))

    X = np.empty((n, model.feature_mean.numel())); prev = None
    with torch.inference_mode():
        for i in range(n):                                   # acquisition order, session by session
            if d["stream"][i] != prev:
                model.reset_state(); prev = d["stream"][i]
            X[i] = model._step(covs[i]).numpy()
    model.reset_state()
    print(f"features {X.shape} {time.time() - t0:.0f}s", flush=True)

    # check 2: package features == offline NB-102 pipeline (same m_train) on two streams
    st2 = np.unique(d["stream"])[:2]; m2 = np.isin(d["stream"], st2)
    off = featurize(logs[m2], covs[m2], d["stream"][m2], model.m_train.clone(), st2, None)[0]
    diff = float(np.abs(off - X[m2]).max())
    print(f"check 2: package _step features vs offline featurize, max |diff| {diff:.2e}", flush=True)
    assert diff < 1e-6, "package features differ from the offline pipeline"
    del logs, covs

    mu, sd = X.mean(0), X.std(0) + 1e-6; X -= mu; X /= sd
    w = group_weights(d["subject"])
    head = LogisticRegression(C=1e-3, max_iter=500).fit(X, d["y"], sample_weight=w)
    print(f"head: n_iter {int(head.n_iter_.max())}, weighted train accuracy {head.score(X, d['y'], sample_weight=w):.4f}", flush=True)
    with torch.no_grad():
        model.feature_mean.copy_(torch.as_tensor(mu)); model.feature_std.copy_(torch.as_tensor(sd))
        model.classifier.weight.copy_(torch.as_tensor(head.coef_)); model.classifier.bias.copy_(torch.as_tensor(head.intercept_))
        model.standardizer_ready.fill_(True)

    ref = torch.load(REF_PKG / "weights.pt", map_location="cpu", weights_only=True)
    blob = {"cov": {k: v.cpu() for k, v in model.state_dict().items()}, "nets": ref["nets"], "align_prior": ref["align_prior"]}
    tmp = out.with_name("weights.tmp.pt"); torch.save(blob, tmp)
    # check 3: nets and alignment prior unchanged
    back = torch.load(tmp, map_location="cpu", weights_only=True)
    same = torch.equal(back["align_prior"], ref["align_prior"]) and back["nets"].keys() == ref["nets"].keys() and all(
        torch.equal(back["nets"][k][p], ref["nets"][k][p]) for k in ref["nets"] for p in ref["nets"][k])
    print(f"check 3: nets and align_prior identical to NB-087: {same}", flush=True)
    assert same
    os.replace(tmp, out)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB) sha256 {sha(out)}  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
