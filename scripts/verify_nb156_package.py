"""NB-156 package checks (NB-148 + REVE R4 member).  Read-only; GPU preferred; a few minutes.

  1 weights: cov / nets / align_prior bit-identical to NB-148; 2 REVE states; constants W_REVE 0.2, REVE_BN_N0 10
  2 REVE parity: package REVE member (LoRA merged, own alignment) vs the training-code reference (outputs/NB-156/
    reference.npz, streams 4 and 12, one window at a time): max |dp| and argmax agreement
  3 NB-148 parity: package mix == NB-148 fused probabilities (max |diff|)
  4 fused == 0.8 mix + 0.2 REVE; predict == offline equalise(fused)
  5 batch == one-window; deepcopy + reset repeats; reset restores the first window
  6 timing per window vs NB-148 (one window at a time), sealed estimate = NB-148 sealed 620 s x ratio (limit 3600 s)
  7 in-sample replay on streams 4, 5, 12, 13 (in the final fit: a sanity check, not a score)
"""
import copy, hashlib, importlib.util, sys, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb079_known_participant_specialists import COV_CACHE, RAW_CACHE, load_all  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from build_nb101_feature_cache import load as load_raw  # noqa: E402

PKG, BASE = ROOT / "submissions/NB-156-nb148-reve-r4", ROOT / "submissions/NB-148-delay3-n0-10-adabn-prior"
REFZ = ROOT / "tracks/bci_decoding/outputs/NB-156/reference.npz"
NB148_SEALED_S = 620.0


def load(pkg, name):
    spec = importlib.util.spec_from_file_location(name, pkg / "submission.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()
sub, sub148 = load(PKG, "submission156"), load(BASE, "submission148")
device = "cuda" if torch.cuda.is_available() else "cpu"
meta = lambda p: dict(device=device, submission_dir=p, n_chans=41, n_times=480, n_classes=3, sfreq=120)
t0 = time.time(); model = sub.Solver().load_model(meta(PKG)); t_load = time.time() - t0
model148 = sub148.Solver().load_model(meta(BASE))
w, wb = (torch.load(p / "weights.pt", map_location="cpu", weights_only=True) for p in (PKG, BASE))
C = {}
C["1 cov/nets/align_prior identical to NB-148"] = torch.equal(w["align_prior"], wb["align_prior"]) and all(
    torch.equal(w["nets"][k][q], wb["nets"][k][q]) for k in wb["nets"] for q in wb["nets"][k]) and all(
    torch.equal(w["cov"][k], wb["cov"][k]) for k in wb["cov"])
C["1 REVE members / scale / W_REVE / REVE_BN_N0"] = (len(model.reve), w["reve_scale"], sub.W_REVE, sub.REVE_BN_N0)
C["1 load time s"] = round(t_load, 1)

# 2 REVE parity vs training code (raw windows in the training cache order)
d, x = load_raw(); del d["cov"]; R = np.load(REFZ)
assert np.array_equal(d["y"][R["idx"]], R["y"]), "reference order mismatch"
pk = np.zeros_like(R["p"])
for s in np.unique(R["stream"]):
    j = np.flatnonzero(R["stream"] == s); model.reset_state()
    for k in j:
        pk[k] = model.member_probabilities(x[R["idx"][k]][None])[1].cpu().numpy()[0]
C["2 REVE package vs training code: max |dp|"] = round(float(np.abs(pk - R["p"]).max()), 5)
C["2 REVE argmax agreement"] = round(float(np.mean(pk.argmax(1) == R["p"].argmax(1))), 4)

# 3-4 on P04 s3 (stream 5), one window at a time, with timing
d2, raw = load_all(COV_CACHE, RAW_CACHE); del d2["cov"]
idx = np.where(d2["stream"] == 5)[0]; xs = raw[idx]
model.reset_state(); t1 = time.perf_counter()
fused = np.stack([model.fused_probabilities(v[None]).cpu().numpy()[0] for v in xs]); t_new = (time.perf_counter() - t1) / len(xs)
model.reset_state(); parts = [model.member_probabilities(v[None]) for v in xs]
mix = np.stack([p[0].cpu().numpy()[0] for p in parts]); rv = np.stack([p[1].cpu().numpy()[0] for p in parts])
model148.reset_state(); t1 = time.perf_counter()
f148 = np.stack([model148.fused_probabilities(v[None]).cpu().numpy()[0] for v in xs]); t_old = (time.perf_counter() - t1) / len(xs)
C["3 package mix == NB-148 fused: max |diff|"] = float(np.abs(mix - f148).max())
C["4 fused == 0.8 mix + 0.2 REVE: max |diff|"] = float(np.abs(fused - (0.8 * mix + 0.2 * rv)).max())
model.reset_state(); pred = np.array([int(model.predict(v[None])[0]) for v in xs])
C["4 predict == offline equalise(fused)"] = bool(np.array_equal(pred, equalise(fused.astype(np.float64), np.zeros(len(xs)), 1.0, 30, False).argmax(1)))
C["4 argmax differs from NB-148 (windows of P04 s3)"] = int((fused.argmax(1) != f148.argmax(1)).sum())
C["6 timing s/window NB-156 vs NB-148"] = (round(t_new, 4), round(t_old, 4))
C["6 sealed estimate s (NB-148 620 s x ratio; limit 3600)"] = round(NB148_SEALED_S * t_new / t_old)

# 5 batch / deepcopy / reset
xb = raw[np.where(d2["stream"] == 4)[0][:40]]
model.reset_state(); one = np.array([int(model.predict(v[None])[0]) for v in xb])
model.reset_state(); batch = model.predict(xb).cpu().numpy()
C["5 batch == one-window"] = bool(np.array_equal(one, batch))
m2 = copy.deepcopy(model); m2.reset_state(); C["5 deepcopy + reset repeats"] = bool(np.array_equal(one, np.array([int(m2.predict(v[None])[0]) for v in xb])))
del m2
model.reset_state(); first = int(model.predict(xb[:1])[0]); model.predict(xb[1:10]); model.reset_state()
C["5 reset restores first window"] = int(model.predict(xb[:1])[0]) == first

# 7 in-sample replay
rows = []
for s in (4, 5, 12, 13):
    j = np.where(d2["stream"] == s)[0]; model.reset_state()
    pr = np.array([int(model.predict(v[None])[0]) for v in raw[j]])
    rows.append((s, len(j), round(cell_mean(d2["y"][j], pr, d2["stream"][j], d2["context"][j]), 4)))
for k, v in C.items():
    print(f"{k}: {v}")
print("7 in-sample replay (stream, n, cell):", rows)
print("sha256 weights.pt", sha(PKG / "weights.pt")); print("sha256 submission.py", sha(PKG / "submission.py"))
