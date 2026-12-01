"""NB-148 package: NB-110 with the cold-start priors at 10 (review 2026-11-21 option 2; dev NB-143 / NB-144).

Package submissions/NB-148-delay3-n0-10-adabn-prior/submission.py = NB-110's file with
  SessionRecenteredOASLogCov.N0 30 -> 10 (delay3 re-centering), BN_N0 30 -> 10 (causal AdaBN),
  ALIGN_N0 30 -> 10 (causal input alignment); PRIOR_N0 (equalisation) stays 30; no urn.
Dev (shuffled streams, NB-144 'all-10'): LOSO -0.0013 (2/8), known +0.0133 (4/4) vs the shuffle-consistent n0-30
stack; delay3 alone at n0 10 +0.013 / +0.023 (NB-143).

Final fit (as run_nb104_final_fit.py, two changes): the delay head is refit on all 2,655 public windows replayed
through the package's own _step at N0 10, and each training session is replayed in a fixed within-session
shuffle (seed 0, run_nb141 order), as the dev runs re-centred training rows in shuffled order (the sealed order is
no longer chronological).  Nets and alignment prior are copied bit-identical from NB-110.
Checks (abort on failure): 1 package covariances vs feat_delay3.npy (rel err < 1e-4); 2 package _step features vs
offline featurize at N0 10 on two whole shuffled streams (< 1e-6); 3 nets and align_prior identical to NB-110;
4 the package constants are N0 10 / BN_N0 10 / ALIGN_N0 10 / PRIOR_N0 30.
CPU, about 4 GB RAM, about 10-20 min.  Writes weights.pt atomically; skips if it exists (--force to refit).
"""
import argparse, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import run_nb040_robust_session_reference_cv as rc  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb079_known_participant_specialists import COV_CACHE, RAW_CACHE, load_all  # noqa: E402
from run_nb104_final_fit import FEAT, META, load_submission, replay, sha  # noqa: E402
from run_nb141_shuffled_stream_rescore import order  # noqa: E402

PKG = ROOT / "submissions/NB-148-delay3-n0-10-adabn-prior"
REF_PKG = ROOT / "submissions/NB-104-delay3-adabn-prior"          # NB-110
N0, SEED = 10, 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    out = PKG / "weights.pt"
    if out.exists() and not a.force:
        print("exists:", out, "(use --force to refit)"); return
    t0 = time.time(); sub = load_submission(PKG)
    consts = (sub.SessionRecenteredOASLogCov.N0, sub.BN_N0, sub.ALIGN_N0, sub.PRIOR_N0)
    print(f"check 4: package N0 / BN_N0 / ALIGN_N0 / PRIOR_N0 = {consts}", flush=True)
    assert consts == (10, 10.0, 10, 30.0), "package constants are not the NB-148 set"

    d, raw = load_all(COV_CACHE, RAW_CACHE); del d["cov"]; z = np.load(META); n = len(d["y"])
    for k in ("y", "subject", "stream", "run"):
        assert np.array_equal(z[k], d[k]), f"delay3 cache order differs in {k}"
    F = np.load(FEAT, mmap_mode="r"); assert F.shape == (n, 7, 123, 123), F.shape
    stream = d["stream"]
    model = sub.SessionRecenteredOASLogCov(n_chans=41, n_times=480, n_classes=3, sfreq=120.0, device="cpu")

    worst = 0.0
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s)[:64]
        with torch.inference_mode():
            pc = model.band_covariances(raw[idx])
        ref = torch.as_tensor(np.asarray(F[idx]), dtype=torch.float64); worst = max(worst, float((pc - ref).abs().max() / ref.abs().max()))
    print(f"check 1: package covariances vs cache, max relative error {worst:.2e}", flush=True)
    assert worst < 1e-4; del raw

    log_sum = torch.zeros(7, 123, 123, dtype=torch.float64)
    with torch.inference_mode():
        for i in range(0, n, 64):
            log_sum += sub._eig_apply(torch.as_tensor(np.asarray(F[i:i + 64]), dtype=torch.float64), torch.log).sum(0)
    model.m_train.copy_(log_sum / n)

    o = order(stream, SEED)                                        # within-session shuffle, stream blocks in place
    X = replay(model, F, stream, o)                                # rows of X follow o
    y, subj, st_o = d["y"][o], d["subject"][o], stream[o]
    print(f"features {X.shape} (shuffled replay, N0 {model.N0}) {time.time() - t0:.0f}s", flush=True)

    st2 = np.unique(stream)[:2]; r2 = np.flatnonzero(np.isin(st_o, st2))          # positions in shuffled order
    c2 = torch.as_tensor(np.asarray(F[o[r2]]), dtype=torch.float64)
    rc.N0 = N0
    off = rc.featurize(sub._eig_apply(c2, torch.log), c2, st_o[r2], model.m_train.clone(), st2, None)[0]; del c2
    rc.N0 = 30
    diff = float(np.abs(off - X[r2]).max())
    print(f"check 2: package _step (N0 10) vs offline featurize (N0 10), shuffled streams, max |diff| {diff:.2e}", flush=True)
    assert diff < 1e-6, "package features differ from the offline pipeline"

    mu, sd = X.mean(0), X.std(0) + 1e-6; X -= mu; X /= sd
    w = group_weights(subj); t1 = time.time()
    head = LogisticRegression(C=1e-3, max_iter=500).fit(X, y, sample_weight=w)
    print(f"head: n_iter {int(head.n_iter_.max())}, fit {time.time() - t1:.0f}s, weighted train accuracy {head.score(X, y, sample_weight=w):.4f}", flush=True)
    del X
    with torch.no_grad():
        model.feature_mean.copy_(torch.as_tensor(mu)); model.feature_std.copy_(torch.as_tensor(sd))
        model.classifier.weight.copy_(torch.as_tensor(head.coef_)); model.classifier.bias.copy_(torch.as_tensor(head.intercept_))
        model.standardizer_ready.fill_(True)

    ref = torch.load(REF_PKG / "weights.pt", map_location="cpu", weights_only=True)
    blob = {"cov": {k: v.cpu() for k, v in model.state_dict().items()}, "nets": ref["nets"], "align_prior": ref["align_prior"]}
    tmp = out.with_name("weights.tmp.pt"); torch.save(blob, tmp)
    back = torch.load(tmp, map_location="cpu", weights_only=True)
    same = torch.equal(back["align_prior"], ref["align_prior"]) and back["nets"].keys() == ref["nets"].keys() and all(
        torch.equal(back["nets"][k][p], ref["nets"][k][p]) for k in ref["nets"] for p in ref["nets"][k])
    print(f"check 3: nets and align_prior identical to NB-110: {same}", flush=True)
    assert same
    os.replace(tmp, out)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB) sha256 {sha(out)}  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
