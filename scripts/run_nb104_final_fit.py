"""NB-110 (NB-104 package): final fit of the order-3 delay-covariance head and weights.pt.

Default: submissions/NB-104-delay3-adabn-prior (order-3 delay branch, no stretch).
--stretch: submissions/NB-104-delay3-stretch-adabn-prior (adds the NB-109 per-session stretch; use ONLY
           if NB-109 passed its gate, fold-in rule and C 3e-4 confirmation).

As run_nb103_final_fit.py: the package's own SessionRecenteredOASLogCov (order 3), all 10 public subjects
(2,655 windows), m_train = mean matrix log over all windows, acquisition-order replay through the
module's own _step (reset per stream), standardiser, LogisticRegression(C 1e-3, max_iter 500) with
subject-balanced weights.  Nets and the alignment prior are copied unchanged from the NB-103 weights.pt.

Checks before saving (abort on failure):
  1. the package's band_covariances on raw windows reproduce the cached NB-104 features (feat_delay3.npy)
     to a relative error < 1e-4 (64 windows of every stream);
  2. the package's _step features equal the offline NB-104 pipeline (run_nb040 featurize, same m_train)
     on two whole streams, max |diff| < 1e-6;  with --stretch also after the NB-109 stretch (run_nb109);
  3. nets and align_prior in the new weights.pt are bit-identical to NB-103's.
CPU, about 4 GB RAM peak (features 2,655 x 53,382 float64 = 1.1 GB; the 1.1 GB feature cache is memory-
mapped), about 10-20 min.  Writes weights.pt atomically; skips if it exists (use --force).
"""
import argparse, hashlib, importlib.util, os, shutil, sys, time, types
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

BASE = ROOT / "submissions/NB-104-delay3-adabn-prior"
STRETCH_PKG = ROOT / "submissions/NB-104-delay3-stretch-adabn-prior"
REF_PKG = ROOT / "submissions/NB-103-delay-adabn-prior"
O = ROOT / "tracks/bci_decoding/outputs/NB-101"
FEAT, META = O / "feat_delay3.npy", O / "feat_delay3_meta.npz"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()


def load_submission(pkg):
    if "benchmark_utils.base_solver" not in sys.modules:   # as run_nb039: only the model classes are needed
        try:
            import benchmark_utils.base_solver  # noqa: F401
        except ImportError:
            pkg_ = sys.modules.setdefault("benchmark_utils", types.ModuleType("benchmark_utils"))
            bs = types.ModuleType("benchmark_utils.base_solver"); bs.CompetSolver = object
            sys.modules["benchmark_utils.base_solver"] = bs; pkg_.base_solver = bs
    spec = importlib.util.spec_from_file_location("nb104_submission", pkg / "submission.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


def replay(model, F, stream, rows):
    """Package _step features for the given rows (acquisition order, reset at each new stream)."""
    out, prev = [], None
    with torch.inference_mode():
        for i in rows:
            if stream[i] != prev:
                model.reset_state(); prev = stream[i]
            out.append(model._step(torch.as_tensor(F[i], dtype=torch.float64)).numpy())
    model.reset_state(); return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--stretch", action="store_true", help="NB-109 stretch variant (only after NB-109 passed)")
    a = ap.parse_args()
    pkg = STRETCH_PKG if a.stretch else BASE
    if a.stretch and not (pkg / "submission.py").exists():
        pkg.mkdir(parents=True, exist_ok=True); shutil.copy2(BASE / "submission.py", pkg / "submission.py")
    out = pkg / "weights.pt"
    if out.exists() and not a.force:
        print("exists:", out, "(use --force to refit)"); return
    t0 = time.time(); sub = load_submission(pkg)

    d, raw = load_all(COV_CACHE, RAW_CACHE); del d["cov"]       # all splits, (stream, run, onset) order
    z = np.load(META); n = len(d["y"])
    assert len(z["y"]) == n, f"delay3 cache has {len(z['y'])} rows, raw has {n}"
    for k in ("y", "subject", "stream", "run"):
        assert np.array_equal(z[k], d[k]), f"delay3 cache order differs in {k}"
    assert np.allclose(z["onset"], d["onset"]) and tuple(z["lags"].tolist()) == sub.SessionRecenteredOASLogCov.LAGS and int(z["order"]) == 3
    F = np.load(FEAT, mmap_mode="r"); assert F.shape == (n, 7, 123, 123), F.shape
    stream = d["stream"]
    print(f"windows {n}, subjects {sorted(set(d['subject'].tolist()))}, streams {len(np.unique(stream))}, pkg {pkg.name}", flush=True)

    model = sub.SessionRecenteredOASLogCov(n_chans=41, n_times=480, n_classes=3, sfreq=120.0, device="cpu")

    # check 1: package covariances == cached NB-104 features
    worst = 0.0
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s)[:64]
        with torch.inference_mode():
            pc = model.band_covariances(raw[idx])
        ref = torch.as_tensor(np.asarray(F[idx]), dtype=torch.float64)
        worst = max(worst, float((pc - ref).abs().max() / ref.abs().max()))
    print(f"check 1: package order-3 delay covariances vs cache, max relative error {worst:.2e}", flush=True)
    assert worst < 1e-4, "package covariances do not reproduce the NB-104 features"
    del raw

    log_sum = torch.zeros(7, 123, 123, dtype=torch.float64)
    with torch.inference_mode():
        for i in range(0, n, 64):
            log_sum += sub._eig_apply(torch.as_tensor(np.asarray(F[i:i + 64]), dtype=torch.float64), torch.log).sum(0)
    model.m_train.copy_(log_sum / n)

    X = replay(model, F, stream, range(n))
    print(f"features {X.shape} {time.time() - t0:.0f}s", flush=True)

    # check 2: package features == offline NB-104 pipeline (same m_train) on two streams
    st2 = np.unique(stream)[:2]; r2 = np.flatnonzero(np.isin(stream, st2))
    c2 = torch.as_tensor(np.asarray(F[r2]), dtype=torch.float64)
    off = featurize(sub._eig_apply(c2, torch.log), c2, stream[r2], model.m_train.clone(), st2, None)[0]; del c2
    diff = float(np.abs(off - X[r2]).max())
    print(f"check 2: package _step features vs offline featurize, max |diff| {diff:.2e}", flush=True)
    assert diff < 1e-6, "package features differ from the offline pipeline"

    if a.stretch:
        from run_nb109_delay_stretch import stretch  # noqa: E402
        P = X.shape[1] // 7; v0 = np.empty(7)
        for b in range(7):
            Xb = X[:, b * P:(b + 1) * P]; v0[b] = np.einsum("ij,ij->i", Xb, Xb).mean(); stretch(Xb, stream, v0[b])
        model.stretch_v0.copy_(torch.as_tensor(v0)); model.use_stretch.fill_(True)
        diff = float(np.abs(replay(model, F, stream, r2) - X[r2]).max())
        print(f"check 2b: package stretched features vs offline NB-109 stretch, max |diff| {diff:.2e}; v0 {np.round(v0, 2).tolist()}", flush=True)
        assert diff < 1e-6, "package stretch differs from the offline NB-109 stretch"

    mu, sd = X.mean(0), X.std(0) + 1e-6; X -= mu; X /= sd
    w = group_weights(d["subject"]); t1 = time.time()
    head = LogisticRegression(C=1e-3, max_iter=500).fit(X, d["y"], sample_weight=w)
    print(f"head: n_iter {int(head.n_iter_.max())}, fit {time.time() - t1:.0f}s, weighted train accuracy "
          f"{head.score(X, d['y'], sample_weight=w):.4f}", flush=True)
    del X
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
    print(f"check 3: nets and align_prior identical to NB-103: {same}", flush=True)
    assert same
    os.replace(tmp, out)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB) use_stretch {bool(model.use_stretch)} sha256 {sha(out)}  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
