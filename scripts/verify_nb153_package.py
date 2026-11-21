"""NB-153 package checks (spare-slot variants of NB-148), adapted from verify_nb148_package.py.

Against NB-148 (submissions/NB-148-delay3-n0-10-adabn-prior):
  constants; root nets / align_prior identical to NB-148; cov branch order 3 and, for --d3-n0 10, identical to
  NB-148's; parity: NB-148 code with SessionRecenteredOASLogCov.N0 patched to the package's value, loaded with the
  package's root weights, reproduces half A of the package exactly;
  two-set only: fused == 0.5 (fused_A + fused_B) where A and B are loaded independently through the NB-148 Solver
  from the root and set_b (max |diff| 0); set B differs from A only in the 18 BatchNorm nets; the second set changes
  some argmaxes;
  predict == offline equalise(fused) (P04 s3); predict output type / dtype / device equal to NB-148's; batch ==
  one-window; deepcopy + reset determinism; reset restores the first window; per-window timing vs NB-148 and a
  sealed estimate from NB-148's measured 620 s (limit 3600 s); in-sample sanity replay on the P04/P10 later streams
  (these streams were in the final fit: not a score); SHA-256s.
Read-only; CPU or GPU; a few minutes, about 2 GB RAM.
Usage: verify_nb153_package.py --package submissions/NB-153-...
"""
import argparse, copy, hashlib, importlib.util, sys, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb079_known_participant_specialists import COV_CACHE, RAW_CACHE, load_all  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--package", required=True)
PKG = Path(ap.parse_args().package)
if not PKG.is_absolute():
    PKG = ROOT / PKG
REF = ROOT / "submissions/NB-148-delay3-n0-10-adabn-prior"
NB148_SEALED_S = 620.0
TWO = (PKG / "set_b" / "weights.pt").exists()


def load(pkg, name):
    spec = importlib.util.spec_from_file_location(name, pkg / "submission.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


device = "cuda" if torch.cuda.is_available() else "cpu"
meta = lambda p: dict(device=device, submission_dir=str(p), n_chans=41, n_times=480, n_classes=3, sfreq=120)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()
sub, ref = load(PKG, "submission"), load(REF, "submission148")
model, model148 = sub.Solver().load_model(meta(PKG)), ref.Solver().load_model(meta(REF))
w, w148 = (torch.load(p / "weights.pt", map_location="cpu", weights_only=True) for p in (PKG, REF))
n0 = sub.SessionRecenteredOASLogCov.N0
same_sd = lambda a, b: a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
checks = {
    "two-set package": TWO,
    "constants N0/BN_N0/ALIGN_N0/PRIOR_N0": (n0, sub.BN_N0, sub.ALIGN_N0, sub.PRIOR_N0),
    "root nets + align_prior identical to NB-148": torch.equal(w["align_prior"], w148["align_prior"]) and all(
        same_sd(w["nets"][k], w148["nets"][k]) for k in w148["nets"]) and w["nets"].keys() == w148["nets"].keys(),
    "cov branch is order-3 delay (m_train 7 x 123 x 123)": tuple(w["cov"]["m_train"].shape) == (7, 123, 123),
    "cov branch identical to NB-148": same_sd(w["cov"], w148["cov"]),
}
if TWO:
    wb = torch.load(PKG / "set_b" / "weights.pt", map_location="cpu", weights_only=True)
    diff_keys = sorted(k for k in w["nets"] if not same_sd(w["nets"][k], wb["nets"][k]))
    checks["set B: cov / align_prior identical to root"] = same_sd(wb["cov"], w["cov"]) and torch.equal(wb["align_prior"], w["align_prior"])
    checks["set B: nets that differ from root (expect the 18 non-ms)"] = (len(diff_keys), all(not k.startswith("ms") for k in diff_keys))

d, raw = load_all(COV_CACHE, RAW_CACHE); del d["cov"]
idx = np.where(d["stream"] == 5)[0]; x = raw[idx]                                   # P04 s3, one window at a time
fwd = lambda m: (m.reset_state(), np.stack([m.fused_probabilities(v[None]).cpu().numpy()[0] for v in x]))[1]
t0 = time.perf_counter(); fused = fwd(model); t_new = (time.perf_counter() - t0) / len(x)
t0 = time.perf_counter(); fused148 = fwd(model148); t_old = (time.perf_counter() - t0) / len(x)
# parity of half A with NB-148 code (constant patched) + the package's root weights
px = load(REF, "submission148_patched"); px.SessionRecenteredOASLogCov.N0 = n0
ma = px.Solver().load_model(meta(PKG)); fa = fwd(ma)
if TWO:
    mb = px.Solver().load_model(meta(PKG / "set_b")); fb = fwd(mb)
    checks["fused == 0.5 (A + B), independent loads, max |diff|"] = float(np.abs(fused - 0.5 * (fa + fb)).max())
    checks["set B alone vs A alone: argmax differs (windows)"] = int((fa.argmax(1) != fb.argmax(1)).sum())
else:
    checks["parity: NB-148 code with N0 patched + package weights == package fused, max |diff|"] = float(np.abs(fa - fused).max())
model.reset_state(); pred = np.array([int(model.predict(v[None])[0]) for v in x])
off = equalise(fused.astype(np.float64), np.zeros(len(x)), 1.0, 30, False).argmax(1)
checks["package predict == offline equalise(fused) (P04 s3)"] = bool(np.array_equal(pred, off))
checks["fused argmax differs from NB-148 (windows of P04 s3)"] = int((fused.argmax(1) != fused148.argmax(1)).sum())
model.reset_state(); model148.reset_state()
o_new, o_old = model.predict(x[:3]), model148.predict(x[:3])
checks["predict output type/dtype/device == NB-148's"] = (type(o_new) is type(o_old)) and getattr(o_new, "dtype", None) == getattr(o_old, "dtype", None) \
    and str(getattr(o_new, "device", "")) == str(getattr(o_old, "device", ""))
checks["timing s/window package vs NB-148"] = (round(t_new, 4), round(t_old, 4))
checks["timing: sealed estimate s (NB-148 620 s x ratio; limit 3600)"] = round(NB148_SEALED_S * t_new / t_old)
idx = np.where(d["stream"] == 4)[0][:40]; x = raw[idx]
model.reset_state(); one = np.array([int(model.predict(v[None])[0]) for v in x])
model.reset_state(); batch = np.asarray(model.predict(x).cpu().numpy())
checks["batch == one-window"] = bool(np.array_equal(one, batch))
m2 = copy.deepcopy(model); m2.reset_state(); again = np.array([int(m2.predict(v[None])[0]) for v in x])
checks["deepcopy+reset repeats"] = bool(np.array_equal(one, again))
model.reset_state(); first = int(model.predict(x[:1])[0]); model.predict(x[1:10]); model.reset_state()
checks["reset restores first window"] = int(model.predict(x[:1])[0]) == first
rows = []
for s in (4, 5, 12, 13):
    idx = np.where(d["stream"] == s)[0]; m = copy.deepcopy(model); m.reset_state()
    pr = np.array([int(m.predict(v[None])[0]) for v in raw[idx]])
    rows.append((s, len(idx), round(cell_mean(d["y"][idx], pr, d["stream"][idx], d["context"][idx]), 4), np.bincount(pr, minlength=3).tolist()))
for k, v in checks.items():
    print(f"{k}: {v}")
print("in-sample replay (stream, n, cell, predicted counts):", rows)
print("package", PKG.name)
for f in sorted(p for p in PKG.rglob("*") if p.is_file()):
    print("sha256", f.relative_to(PKG).as_posix(), sha(f))
if PKG.with_suffix(".zip").exists():
    print("sha256 zip", sha(PKG.with_suffix(".zip")))
