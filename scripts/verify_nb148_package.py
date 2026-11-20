"""NB-148 package checks (NB-110 with cold-start priors 10), adapted from verify_nb104_package.py, against NB-110:
constants N0 / BN_N0 / ALIGN_N0 / PRIOR_N0 = 10 / 10 / 10 / 30; parity: NB-110's code with those three constants
patched to 10 and loaded with NB-148's weights reproduces NB-148's fused probabilities exactly (so the only changes
are the constants and the refit delay head).  Remaining checks as below (reference NB-110 instead of NB-103):
nets / align_prior identical to NB-103; cov branch is order 3 (m_train 7 x 123 x 123) and reports its
stretch flag; prior-equalisation parity with the NB-086 offline code; the package's predict equals
offline equalise(0.4 cov + 0.1 ms + 0.5 nets) on its own fused probabilities; fused - fused(NB-103) is
exactly 0.4 (cov - cov103); one-window vs batch equivalence; reset / deep-copy determinism; an in-sample
sanity replay on the P04/P10 later streams; per-window timing vs NB-103 (one stream, one window at a
time) with the sealed-run extrapolation from NB-103's measured 567 s; SHA-256s.
Read-only; CPU or GPU; a few minutes, about 2 GB RAM.
Usage: verify_nb148_package.py"""
import argparse, copy, hashlib, importlib.util, sys, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb079_known_participant_specialists import COV_CACHE, RAW_CACHE, load_all  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--package", default=str(ROOT / "submissions/NB-148-delay3-n0-10-adabn-prior"))
PKG, REF = Path(ap.parse_args().package), ROOT / "submissions/NB-104-delay3-adabn-prior"
NB103_SEALED_S = 644.0  # NB-116 sealed duration (NB-110 + urn; conservative for NB-110), limit 3600 s


def load(pkg, name):
    spec = importlib.util.spec_from_file_location(name, pkg / "submission.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


sub, sub103 = load(PKG, "submission"), load(REF, "submission103")
device = "cuda" if torch.cuda.is_available() else "cpu"
meta = lambda p: dict(device=device, submission_dir=p, n_chans=41, n_times=480, n_classes=3, sfreq=120)
model, model103 = sub.Solver().load_model(meta(PKG)), sub103.Solver().load_model(meta(REF))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()
w, w103 = (torch.load(p / "weights.pt", map_location="cpu", weights_only=True) for p in (PKG, REF))
checks = {"constants N0/BN_N0/ALIGN_N0/PRIOR_N0": (sub.SessionRecenteredOASLogCov.N0, sub.BN_N0, sub.ALIGN_N0, sub.PRIOR_N0),
    "nets + align_prior identical to NB-110": torch.equal(w["align_prior"], w103["align_prior"]) and all(
    torch.equal(w["nets"][k][q], w103["nets"][k][q]) for k in w103["nets"] for q in w103["nets"][k]),
    "cov branch is 123 x 123 order-3 delay (m_train shape)": tuple(w["cov"]["m_train"].shape) == (7, 123, 123),
    "use_stretch (NB-109)": bool(w["cov"]["use_stretch"])}

d, raw = load_all(COV_CACHE, RAW_CACHE); del d["cov"]
# 1) equalisation parity, random probabilities
rng = np.random.default_rng(0); p = rng.dirichlet(np.ones(3) * 0.7, size=200)
model.reset_state(); z = model._equalise(torch.from_numpy(p).to(device)).cpu().numpy()
q = np.exp(z - z.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
checks["equalise parity (random, max |dp|)"] = float(np.abs(q - equalise(p, np.zeros(len(p)), 1.0, 30, False)).max())
# 2) predict == offline equalise(fused), one window at a time (P04 s3), with timing
idx = np.where(d["stream"] == 5)[0]; x = raw[idx]
model.reset_state(); t0 = time.perf_counter(); fused = np.stack([model.fused_probabilities(v[None]).cpu().numpy()[0] for v in x])
t_new = (time.perf_counter() - t0) / len(x)
model.reset_state(); pred = np.array([int(model.predict(v[None])[0]) for v in x])
off = equalise(fused.astype(np.float64), np.zeros(len(x)), 1.0, 30, False).argmax(1)
checks["package predict == offline equalise(fused) (P04 s3)"] = bool(np.array_equal(pred, off))
model103.reset_state(); t0 = time.perf_counter(); fused103 = np.stack([model103.fused_probabilities(v[None]).cpu().numpy()[0] for v in x])
t_old = (time.perf_counter() - t0) / len(x)
model.cov.reset_state(); model103.cov.reset_state()
with torch.inference_mode():
    c = np.stack([torch.softmax(model.cov(v[None]), 1).float().cpu().numpy()[0] for v in x])
    c103 = np.stack([torch.softmax(model103.cov(v[None]), 1).float().cpu().numpy()[0] for v in x])
px = load(REF, "submission_patched"); px.BN_N0 = 10.0; px.ALIGN_N0 = 10; px.SessionRecenteredOASLogCov.N0 = 10
mx = px.Solver().load_model(meta(PKG)); mx.reset_state()
fx = np.stack([mx.fused_probabilities(v[None]).cpu().numpy()[0] for v in x])
checks["parity: NB-110 code with constants 10 + NB-148 weights == NB-148 fused, max |diff|"] = float(np.abs(fx - fused).max())
checks["fused argmax differs from NB-110's (windows of P04 s3)"] = int((fused.argmax(1) != fused103.argmax(1)).sum())
checks["cov branch argmax differs from NB-110's (windows)"] = int((c.argmax(1) != c103.argmax(1)).sum())
checks["timing: s/window NB-148 vs NB-110 (one window at a time)"] = (round(t_new, 4), round(t_old, 4))
checks["timing: sealed estimate s (NB-116 644 s x ratio; limit 3600)"] = round(NB103_SEALED_S * t_new / t_old)
# 3) batch vs one-window
idx = np.where(d["stream"] == 4)[0][:40]; x = raw[idx]
model.reset_state(); one = np.array([int(model.predict(v[None])[0]) for v in x])
model.reset_state(); batch = model.predict(x).cpu().numpy()
checks["batch == one-window"] = bool(np.array_equal(one, batch))
# 4) reset + deepcopy determinism
m2 = copy.deepcopy(model); m2.reset_state(); again = np.array([int(m2.predict(v[None])[0]) for v in x])
checks["deepcopy+reset repeats"] = bool(np.array_equal(one, again))
model.reset_state(); first = int(model.predict(x[:1])[0]); model.predict(x[1:10]); model.reset_state()
checks["reset restores first window"] = int(model.predict(x[:1])[0]) == first
# 5) in-sample sanity replay (these streams were in the final fit: not a score)
rows = []
for s in (4, 5, 12, 13):
    idx = np.where(d["stream"] == s)[0]; m = copy.deepcopy(model); m.reset_state()
    pr = np.array([int(m.predict(v[None])[0]) for v in raw[idx]])
    rows.append((s, len(idx), round(cell_mean(d["y"][idx], pr, d["stream"][idx], d["context"][idx]), 4), np.bincount(pr, minlength=3).tolist()))
for k, v in checks.items():
    print(f"{k}: {v}")
print("in-sample replay (stream, n, cell, predicted counts):", rows)
print("package", PKG.name)
print("sha256 weights.pt", sha(PKG / "weights.pt")); print("sha256 submission.py", sha(PKG / "submission.py"))
