"""NB-084 package checks: AdaBN parity with the NB-083 offline code, one-window vs batch
equivalence, reset/deep-copy determinism, and an in-sample sanity replay on P04/P10 streams."""
import copy, importlib.util, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb079_known_participant_specialists import COV_CACHE, RAW_CACHE, load_all  # noqa: E402
import run_nb083_adabn_full_hybrid as off  # noqa: E402

PKG = ROOT / "submissions/NB-084-hybrid-adabn"
spec = importlib.util.spec_from_file_location("submission", PKG / "submission.py")
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
device = "cuda" if torch.cuda.is_available() else "cpu"
meta = dict(device=device, submission_dir=PKG, n_chans=41, n_times=480, n_classes=3, sfreq=120)
model = sub.Solver().load_model(meta)

d, raw = load_all(COV_CACHE, RAW_CACHE)
checks = {}
# 1) parity: package ShallowNet / FBNet with AdaBN state, one window at a time, vs offline adabn_predict
for key, cls in (("sh0", off.ShallowNet), ("shB1", off.WideShallow), ("fb2", off.FBNet)):
    idx = np.where(d["stream"] == 12)[0][:60]; x = raw[idx]
    ref = cls(41).to(device); ref(torch.from_numpy(x[:2]).to(device))
    ref.load_state_dict(model.nets[key].state_dict()); ref.eval()
    p_off = off.adabn_predict(ref, x, np.zeros(len(x)), 30.0)
    model.reset_state(); p_pkg = []
    with torch.inference_mode():
        for w in x:
            p_pkg.append(torch.softmax(model.nets[key](torch.from_numpy(w[None]).to(device), bn_state=model._bn_state[key]), 1).cpu().numpy()[0])
    checks[f"parity {key}"] = float(np.abs(np.array(p_pkg) - p_off).max())
# 2) batch vs one-window equivalence of the whole predict
idx = np.where(d["stream"] == 4)[0][:40]; x = raw[idx]
model.reset_state(); one = np.array([int(model.predict(w[None])[0]) for w in x])
model.reset_state(); batch = model.predict(x).cpu().numpy()
checks["batch == one-window"] = bool(np.array_equal(one, batch))
# 3) reset + deepcopy determinism
m2 = copy.deepcopy(model); m2.reset_state(); again = np.array([int(m2.predict(w[None])[0]) for w in x])
checks["deepcopy+reset repeats"] = bool(np.array_equal(one, again))
model.reset_state(); first = int(model.predict(x[:1])[0]); model.predict(x[1:10]); model.reset_state()
checks["reset restores first window"] = int(model.predict(x[:1])[0]) == first
# 4) in-sample sanity replay (these streams were in NB-074's training set: not a score)
rows = []
for s in (4, 5, 12, 13):
    idx = np.where(d["stream"] == s)[0]; m = copy.deepcopy(model); m.reset_state()
    pred = np.array([int(m.predict(w[None])[0]) for w in raw[idx]])
    rows.append((s, len(idx), round(cell_mean(d["y"][idx], pred, d["stream"][idx], d["context"][idx]), 4), np.bincount(pred, minlength=3).tolist()))
for k, v in checks.items():
    print(f"{k}: {v}")
print("in-sample replay (stream, n, cell, predicted counts):", rows)
