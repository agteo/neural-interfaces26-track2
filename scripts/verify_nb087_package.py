"""NB-087 package checks: prior-equalisation parity with the NB-086 offline code (on the package's own
fused probabilities and on random inputs), one-window vs batch equivalence, reset/deep-copy determinism,
weights identical to NB-084, and an in-sample sanity replay on the P04/P10 later streams."""
import copy, hashlib, importlib.util, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb079_known_participant_specialists import COV_CACHE, RAW_CACHE, load_all  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402

PKG = ROOT / "submissions/NB-087-hybrid-adabn-prior"
spec = importlib.util.spec_from_file_location("submission", PKG / "submission.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
device = "cuda" if torch.cuda.is_available() else "cpu"
meta = dict(device=device, submission_dir=PKG, n_chans=41, n_times=480, n_classes=3, sfreq=120)
model = sub.Solver().load_model(meta)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()
checks = {"weights identical to NB-084": sha(PKG / "weights.pt") == sha(ROOT / "submissions/NB-084-hybrid-adabn/weights.pt")}

d, raw = load_all(COV_CACHE, RAW_CACHE)
# 1) parity of the equalisation step with the NB-086 offline function, random probabilities
rng = np.random.default_rng(0); p = rng.dirichlet(np.ones(3) * 0.7, size=200)
model.reset_state(); z = model._equalise(torch.from_numpy(p).to(device)).cpu().numpy()
q = np.exp(z - z.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
checks["equalise parity (random, max |dp|)"] = float(np.abs(q - equalise(p, np.zeros(len(p)), 1.0, 30, False)).max())
# 2) parity on the package's own fused probabilities for one stream (one window at a time)
idx = np.where(d["stream"] == 5)[0]; x = raw[idx]
model.reset_state(); fused = np.stack([model.fused_probabilities(w[None]).cpu().numpy()[0] for w in x])
model.reset_state(); pred = np.array([int(model.predict(w[None])[0]) for w in x])
off = equalise(fused.astype(np.float64), np.zeros(len(x)), 1.0, 30, False).argmax(1)
checks["package predict == offline equalise(fused) (P04 s3)"] = bool(np.array_equal(pred, off))
checks["windows changed by equalisation (P04 s3)"] = int((fused.argmax(1) != pred).sum())
# 3) batch vs one-window equivalence of the whole predict
idx = np.where(d["stream"] == 4)[0][:40]; x = raw[idx]
model.reset_state(); one = np.array([int(model.predict(w[None])[0]) for w in x])
model.reset_state(); batch = model.predict(x).cpu().numpy()
checks["batch == one-window"] = bool(np.array_equal(one, batch))
# 4) reset + deepcopy determinism
m2 = copy.deepcopy(model); m2.reset_state(); again = np.array([int(m2.predict(w[None])[0]) for w in x])
checks["deepcopy+reset repeats"] = bool(np.array_equal(one, again))
model.reset_state(); first = int(model.predict(x[:1])[0]); model.predict(x[1:10]); model.reset_state()
checks["reset restores first window"] = int(model.predict(x[:1])[0]) == first
# 5) in-sample sanity replay (these streams were in NB-074's training set: not a score)
rows = []
for s in (4, 5, 12, 13):
    idx = np.where(d["stream"] == s)[0]; m = copy.deepcopy(model); m.reset_state()
    pr = np.array([int(m.predict(w[None])[0]) for w in raw[idx]])
    rows.append((s, len(idx), round(cell_mean(d["y"][idx], pr, d["stream"][idx], d["context"][idx]), 4), np.bincount(pr, minlength=3).tolist()))
for k, v in checks.items():
    print(f"{k}: {v}")
print("in-sample replay (stream, n, cell, predicted counts):", rows)
print("sha256 weights.pt", sha(PKG / "weights.pt")); print("sha256 submission.py", sha(PKG / "submission.py"))
