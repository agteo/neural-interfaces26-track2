"""NB-153: build a spare-slot package from NB-148 (sealed 0.756) with the NB-151 variants that met their bar.

  --d3-n0 5      delay3 re-centering prior 5 (NB-151 V1): patches SessionRecenteredOASLogCov.N0 10 -> 5 in NB-148's
                 submission.py and refits the delay head on all 2,655 public windows replayed through the package's
                 own _step at N0 5 in the seed-0 within-session shuffle (as run_nb148_final_fit.py, N0 parameterised).
                 With --d3-n0 10 the cov branch is copied bit-identical from NB-148.
  --two-set      second net set (NB-151 V2): set_b/weights.pt = this package's cov + align_prior + NB-148's ms nets +
                 the 18 NB-152 session-BN nets.  submission.py gets a wrapper APPENDED (NB-148 code untouched): the
                 Solver loads the package twice (root weights.pt and set_b/weights.pt) and predicts
                 equalise_A(0.5 fused_A + 0.5 fused_B).  Both halves share the cov and ms members, so this is exactly
                 0.4 d3 + 0.1 ms + 0.5 mean(36 nets) as scored in NB-151; the cov branch is computed twice (about 2x
                 runtime, NB-148 620 s sealed, limit 3600 s; verify_nb153_package.py measures it).

Writes submissions/NB-153-d3n0{N}-{one,two}set/ (submission.py, weights.pt[, set_b/weights.pt]) and the .zip.
Checks (abort on failure): constants; covariances vs cache (refit only); package _step vs offline featurize (refit
only); NB-152 nets match NB-148's keys / tensor shapes; NB-152 alignment prior == NB-148 align_prior (same data);
ms nets and align_prior identical to NB-148; wrapper loads and both halves differ only in the 18 nets.
CPU, about 4 GB RAM, 10-20 min with a refit, under a minute without.  Then run verify_nb153_package.py and
replay_official_stream.py --package <dir>.
Usage: run_nb153_build_package.py --d3-n0 {5,10} [--two-set] [--force]
"""
import argparse, os, re, shutil, sys, time, zipfile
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

BASE = ROOT / "submissions/NB-148-delay3-n0-10-adabn-prior"
NB152 = ROOT / "tracks/bci_decoding/outputs/NB-152/nets.pt"
SEED = 0

WRAPPER = '''

# ---------------------------------------------------------------------------------------------------------------
# NB-153 two-set wrapper (appended; the NB-148 code above is unchanged).  The package is loaded twice: the root
# weights.pt (NB-148's 24 nets) and set_b/weights.pt (same cov branch, alignment prior and ms nets; the 18 BatchNorm
# nets replaced by the NB-152 session-BN fits).  Prediction = equalise_A(0.5 fused_A + 0.5 fused_B), i.e.
# 0.4 delay3 + 0.1 ms + 0.5 mean(36 nets) followed by the causal prior equalisation.  All per-session state lives in
# the two halves and is cleared by reset_state().
import os as _nb153_os


class _NB153TwoSet(torch.nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def reset_state(self):
        self.a.reset_state()
        self.b.reset_state()

    def fused_probabilities(self, x):
        return 0.5 * (self.a.fused_probabilities(x) + self.b.fused_probabilities(x))

    def predict(self, x):
        with torch.no_grad():
            return self.a._equalise(self.fused_probabilities(x)).argmax(1)


_NB148Solver = Solver


class Solver(_NB148Solver):
    def load_model(self, meta):
        a = super().load_model(meta)
        meta_b = dict(meta)
        meta_b["submission_dir"] = _nb153_os.path.join(str(meta["submission_dir"]), "set_b")
        b = super().load_model(meta_b)
        both = _NB153TwoSet(a, b)
        for k, v in list(vars(self).items()):       # in case the base Solver keeps a handle on its model
            if v is a or v is b:
                setattr(self, k, both)
        return both
'''


def patch_d3_n0(src, n0):
    pat = re.compile(r"(?m)^(\s+N0\s*=\s*)10\b")
    hits = pat.findall(src)
    assert len(hits) == 1, f"expected exactly one indented 'N0 = 10' (SessionRecenteredOASLogCov.N0), found {len(hits)}"
    return pat.sub(lambda m: f"{m.group(1)}{n0}", src)


def refit_cov(sub, n0):
    """As run_nb148_final_fit.main with N0 parameterised; returns the cov state_dict."""
    t0 = time.time()
    d, raw = load_all(COV_CACHE, RAW_CACHE); del d["cov"]; z = np.load(META); n = len(d["y"])
    for k in ("y", "subject", "stream", "run"):
        assert np.array_equal(z[k], d[k]), f"delay3 cache order differs in {k}"
    F = np.load(FEAT, mmap_mode="r"); assert F.shape == (n, 7, 123, 123), F.shape
    stream = d["stream"]
    model = sub.SessionRecenteredOASLogCov(n_chans=41, n_times=480, n_classes=3, sfreq=120.0, device="cpu")
    assert model.N0 == n0, (model.N0, n0)
    worst = 0.0
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s)[:64]
        with torch.inference_mode():
            pc = model.band_covariances(raw[idx])
        ref = torch.as_tensor(np.asarray(F[idx]), dtype=torch.float64); worst = max(worst, float((pc - ref).abs().max() / ref.abs().max()))
    print(f"check: package covariances vs cache, max relative error {worst:.2e}", flush=True)
    assert worst < 1e-4; del raw
    log_sum = torch.zeros(7, 123, 123, dtype=torch.float64)
    with torch.inference_mode():
        for i in range(0, n, 64):
            log_sum += sub._eig_apply(torch.as_tensor(np.asarray(F[i:i + 64]), dtype=torch.float64), torch.log).sum(0)
    model.m_train.copy_(log_sum / n)
    o = order(stream, SEED)
    X = replay(model, F, stream, o)
    y, subj, st_o = d["y"][o], d["subject"][o], stream[o]
    print(f"features {X.shape} (shuffled replay, N0 {model.N0}) {time.time() - t0:.0f}s", flush=True)
    st2 = np.unique(stream)[:2]; r2 = np.flatnonzero(np.isin(st_o, st2))
    c2 = torch.as_tensor(np.asarray(F[o[r2]]), dtype=torch.float64)
    rc.N0 = n0
    off = rc.featurize(sub._eig_apply(c2, torch.log), c2, st_o[r2], model.m_train.clone(), st2, None)[0]; del c2
    rc.N0 = 30
    diff = float(np.abs(off - X[r2]).max())
    print(f"check: package _step (N0 {n0}) vs offline featurize, shuffled streams, max |diff| {diff:.2e}", flush=True)
    assert diff < 1e-6, "package features differ from the offline pipeline"
    mu, sd = X.mean(0), X.std(0) + 1e-6; X -= mu; X /= sd
    w = group_weights(subj); t1 = time.time()
    head = LogisticRegression(C=1e-3, max_iter=500).fit(X, y, sample_weight=w)
    print(f"head: n_iter {int(head.n_iter_.max())}, fit {time.time() - t1:.0f}s, weighted train acc {head.score(X, y, sample_weight=w):.4f}", flush=True)
    del X
    with torch.no_grad():
        model.feature_mean.copy_(torch.as_tensor(mu)); model.feature_std.copy_(torch.as_tensor(sd))
        model.classifier.weight.copy_(torch.as_tensor(head.coef_)); model.classifier.bias.copy_(torch.as_tensor(head.intercept_))
        model.standardizer_ready.fill_(True)
    return {k: v.cpu() for k, v in model.state_dict().items()}


def set_b_nets(base_nets, base_prior):
    z = torch.load(NB152, map_location="cpu", weights_only=True); new = z["nets"]
    pd_ = float((z["prior"].double() - base_prior.double()).abs().max() / base_prior.double().abs().max())
    print(f"check: NB-152 alignment prior vs NB-148 align_prior, max relative diff {pd_:.2e}", flush=True)
    assert pd_ < 1e-5, "NB-152 nets were aligned with a different prior than the package uses"
    assert set(new) <= set(base_nets), f"NB-152 keys not in NB-148: {sorted(set(new) - set(base_nets))}"
    rest = sorted(set(base_nets) - set(new))
    assert len(new) == 18 and all(k.startswith("ms") for k in rest), f"unexpected key split: kept {rest}"
    for k in new:
        a, b = base_nets[k], new[k]
        assert a.keys() == b.keys() and all(a[p].shape == b[p].shape for p in a), f"{k}: state_dict layout differs"
    out = {k: (new[k] if k in new else base_nets[k]) for k in base_nets}
    print(f"set B: {len(new)} nets replaced by NB-152, kept {rest}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d3-n0", type=int, choices=(5, 10), required=True)
    ap.add_argument("--two-set", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    assert a.d3_n0 != 10 or a.two_set, "--d3-n0 10 without --two-set is NB-148 itself"
    pkg = ROOT / f"submissions/NB-153-d3n0{a.d3_n0}-{'two' if a.two_set else 'one'}set"
    if pkg.exists():
        assert a.force, f"{pkg} exists (use --force to rebuild)"
        shutil.rmtree(pkg)
    tmp = pkg.with_name(pkg.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    src = (BASE / "submission.py").read_text(encoding="utf-8")
    if a.d3_n0 != 10:
        src = patch_d3_n0(src, a.d3_n0)
    if a.two_set:
        src = src.rstrip("\n") + "\n" + WRAPPER
    (tmp / "submission.py").write_text(src, encoding="utf-8")
    sub = load_submission(tmp)
    consts = (sub.SessionRecenteredOASLogCov.N0, sub.BN_N0, sub.ALIGN_N0, sub.PRIOR_N0)
    print(f"check: package N0 / BN_N0 / ALIGN_N0 / PRIOR_N0 = {consts}", flush=True)
    assert consts == (a.d3_n0, 10.0, 10, 30.0), "package constants are not the intended set"

    base = torch.load(BASE / "weights.pt", map_location="cpu", weights_only=True)
    cov = base["cov"] if a.d3_n0 == 10 else refit_cov(sub, a.d3_n0)
    blob_a = {"cov": cov, "nets": base["nets"], "align_prior": base["align_prior"]}
    torch.save(blob_a, tmp / "weights.pt")
    if a.two_set:
        (tmp / "set_b").mkdir()
        torch.save({"cov": cov, "nets": set_b_nets(base["nets"], base["align_prior"]), "align_prior": base["align_prior"]},
                   tmp / "set_b" / "weights.pt")
        # load once through the wrapper: both halves must differ only in the replaced nets
        device = "cuda" if torch.cuda.is_available() else "cpu"
        m = sub.Solver().load_model(dict(device=device, submission_dir=str(tmp), n_chans=41, n_times=480, n_classes=3, sfreq=120))
        assert isinstance(m, sub._NB153TwoSet), type(m)
        print("check: wrapper loads both halves", flush=True)
    os.replace(tmp, pkg)

    zp = pkg.with_suffix(".zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(p for p in pkg.rglob("*") if p.is_file()):
            zf.write(f, f.relative_to(pkg).as_posix())
    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
        for nm in names:
            assert zf.read(nm) == (pkg / nm).read_bytes(), f"zip content differs: {nm}"
    print("zip:", zp, names, f"{zp.stat().st_size:,} bytes")
    for f in [zp] + sorted(p for p in pkg.rglob("*") if p.is_file()):
        print("sha256", f.relative_to(ROOT).as_posix(), sha(f))


if __name__ == "__main__":
    main()
