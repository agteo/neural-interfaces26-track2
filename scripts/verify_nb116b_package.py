"""NB-116b checks (this file is verify_nb116_package.py with PKG = the tempered package, BASE = NB-116, plus a
check that fused(116b) - fused(116) == 0.4 (softmax(logits / T) - softmax(logits)) on the delay branch).
Original docstring:
NB-116 package checks (NB-110 + per-run urn prior): weights identical to NB-110; the package's predict
equals the offline NB-112 primary (run_nb100 apply(equalise(fused), 'sched', tau 1)) on its own fused
probabilities, one window at a time, on streams 4, 5, 12, 13 (13 has 199 windows: past the 192-window
schedule); the urn changes some decisions vs NB-110; batch == one-window; deep-copy + reset determinism;
timing vs NB-110.  Read-only; a few minutes, about 2 GB RAM."""
import copy, hashlib, importlib.util, sys, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_nb079_known_participant_specialists import COV_CACHE, RAW_CACHE, load_all  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402

PKG, BASE = ROOT / "submissions/NB-104-delay3-temp-urn-adabn-prior", ROOT / "submissions/NB-104-delay3-urn-adabn-prior"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()


def load(pkg, name):
    spec = importlib.util.spec_from_file_location(name, pkg / "submission.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


device = "cuda" if torch.cuda.is_available() else "cpu"
meta = lambda p: dict(device=device, submission_dir=p, n_chans=41, n_times=480, n_classes=3, sfreq=120)
sub = load(PKG, "sub116b"); model, base = sub.Solver().load_model(meta(PKG)), load(BASE, "sub116").Solver().load_model(meta(BASE))
checks = {"weights.pt identical to NB-116": sha(PKG / "weights.pt") == sha(BASE / "weights.pt")}
d, raw = load_all(COV_CACHE, RAW_CACHE); del d["cov"]
same, changed, t_new, t_old = True, 0, [], []
for s in (4, 5, 12, 13):
    idx = np.flatnonzero(d["stream"] == s); x = raw[idx]
    model.reset_state(); fused = np.stack([model.fused_probabilities(v[None]).cpu().numpy()[0] for v in x]).astype(np.float64)
    off = apply(equalise(fused, np.zeros(len(x)), 1.0, 30, False), np.zeros(len(x)), d["run"][idx], "sched", 1.0).argmax(1)
    model.reset_state(); t0 = time.perf_counter(); pred = np.array([int(model.predict(v[None])[0]) for v in x]); t_new.append((time.perf_counter() - t0) / len(x))
    base.reset_state(); t0 = time.perf_counter(); pb = np.array([int(base.predict(v[None])[0]) for v in x]); t_old.append((time.perf_counter() - t0) / len(x))
    same &= bool(np.array_equal(pred, off)); changed += int((pred != pb).sum())
    if s == 5:
        base.reset_state(); fb = np.stack([base.fused_probabilities(v[None]).cpu().numpy()[0] for v in x]).astype(np.float64)
        model.cov.reset_state(); base.cov.reset_state()
        with torch.inference_mode():
            lg = np.stack([model.cov(v[None]).cpu().numpy()[0] for v in x]).astype(np.float64)
        sm = lambda a: np.exp(a - a.max(1, keepdims=True)) / np.exp(a - a.max(1, keepdims=True)).sum(1, keepdims=True)
        checks["fused - fused116 == 0.4 (temper - plain), max |diff|"] = float(np.abs((fused - fb) - 0.4 * (sm(lg / sub.DELAY_T) - sm(lg))).max())
    print(f"  stream {s}: n {len(x)}, package == offline urn {np.array_equal(pred, off)}, differs from NB-116 on {int((pred != pb).sum())}", flush=True)
checks["package predict == offline NB-112 urn (4 streams)"] = same
checks["decisions changed vs NB-116 (windows; in-sample streams)"] = changed
idx = np.flatnonzero(d["stream"] == 13)[:80]; x = raw[idx]
model.reset_state(); one = np.array([int(model.predict(v[None])[0]) for v in x])
model.reset_state(); batch = model.predict(x).cpu().numpy()
checks["batch == one-window"] = bool(np.array_equal(one, batch))
m2 = copy.deepcopy(model); m2.reset_state(); checks["deepcopy+reset repeats"] = bool(np.array_equal(one, np.array([int(m2.predict(v[None])[0]) for v in x])))
checks["timing s/window NB-116b vs NB-116"] = (round(float(np.mean(t_new)), 4), round(float(np.mean(t_old)), 4))
checks["sealed estimate s (638 x ratio; limit 3600)"] = round(638 * np.mean(t_new) / np.mean(t_old))
for k, v in checks.items():
    print(f"{k}: {v}")
print("sha256 weights.pt", sha(PKG / "weights.pt")); print("sha256 submission.py", sha(PKG / "submission.py"))
