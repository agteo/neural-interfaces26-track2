"""NB-103 package checks (as verify_nb087_package.py, plus the delay branch):
nets / align_prior identical to NB-087; prior-equalisation parity with the NB-086 offline code; the
package's predict equals offline equalise(0.4 cov + 0.1 ms + 0.5 nets) on its own fused probabilities;
one-window vs batch equivalence; reset / deep-copy determinism; the cov branch differs from NB-087's
(it really is the new branch); an in-sample sanity replay on the P04/P10 later streams; SHA-256s.
Read-only; CPU or GPU; a few minutes, about 2 GB RAM."""
import copy, hashlib, importlib.util, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb079_known_participant_specialists import COV_CACHE, RAW_CACHE, load_all  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402

PKG, REF = ROOT / "submissions/NB-103-delay-adabn-prior", ROOT / "submissions/NB-087-hybrid-adabn-prior"


def load(pkg, name):
    spec = importlib.util.spec_from_file_location(name, pkg / "submission.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


sub, sub87 = load(PKG, "submission"), load(REF, "submission87")
device = "cuda" if torch.cuda.is_available() else "cpu"
meta = lambda p: dict(device=device, submission_dir=p, n_chans=41, n_times=480, n_classes=3, sfreq=120)
model, model87 = sub.Solver().load_model(meta(PKG)), sub87.Solver().load_model(meta(REF))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()
w, w87 = (torch.load(p / "weights.pt", map_location="cpu", weights_only=True) for p in (PKG, REF))
checks = {"nets + align_prior identical to NB-087": torch.equal(w["align_prior"], w87["align_prior"]) and all(
    torch.equal(w["nets"][k][q], w87["nets"][k][q]) for k in w87["nets"] for q in w87["nets"][k]),
    "cov branch is 82 x 82 delay (m_train shape)": tuple(w["cov"]["m_train"].shape) == (7, 82, 82)}

d, raw = load_all(COV_CACHE, RAW_CACHE)
# 1) equalisation parity, random probabilities
rng = np.random.default_rng(0); p = rng.dirichlet(np.ones(3) * 0.7, size=200)
model.reset_state(); z = model._equalise(torch.from_numpy(p).to(device)).cpu().numpy()
q = np.exp(z - z.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
checks["equalise parity (random, max |dp|)"] = float(np.abs(q - equalise(p, np.zeros(len(p)), 1.0, 30, False)).max())
# 2) predict == offline equalise(fused), one window at a time (P04 s3)
idx = np.where(d["stream"] == 5)[0]; x = raw[idx]
model.reset_state(); fused = np.stack([model.fused_probabilities(v[None]).cpu().numpy()[0] for v in x])
model.reset_state(); pred = np.array([int(model.predict(v[None])[0]) for v in x])
off = equalise(fused.astype(np.float64), np.zeros(len(x)), 1.0, 30, False).argmax(1)
checks["package predict == offline equalise(fused) (P04 s3)"] = bool(np.array_equal(pred, off))
# the nets / ms parts equal NB-087's, so the fused difference is exactly 0.4 * (cov - cov87)
model87.reset_state(); fused87 = np.stack([model87.fused_probabilities(v[None]).cpu().numpy()[0] for v in x])
model.cov.reset_state(); model87.cov.reset_state()
with torch.inference_mode():
    c = np.stack([torch.softmax(model.cov(v[None]), 1).float().cpu().numpy()[0] for v in x])
    c87 = np.stack([torch.softmax(model87.cov(v[None]), 1).float().cpu().numpy()[0] for v in x])
checks["fused - fused87 == 0.4 (cov - cov87), max |diff|"] = float(np.abs((fused - fused87) - 0.4 * (c - c87)).max())
checks["cov branch argmax differs from NB-087's (windows)"] = int((c.argmax(1) != c87.argmax(1)).sum())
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
print("sha256 weights.pt", sha(PKG / "weights.pt")); print("sha256 submission.py", sha(PKG / "submission.py"))
