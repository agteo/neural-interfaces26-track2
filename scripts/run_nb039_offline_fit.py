"""NB-039b: fit the NB-037 model offline on more public subjects.

The Benchopt ``fit`` only sees the 6 train-split subjects.  This script repeats
the solver's fit (same ``_step`` path, acquisition-order replay, standardizer,
LR C=1e-3) on the cached OAS covariances of a chosen subject set and writes a
``weights.pt`` in the exact NB-037 format, so the unchanged inference-only
``submission.py`` can load it.

    --subjects train   6 train-split subjects  -> must reproduce NB-037 weights
                                                  (parity check, use --parity-with)
    --subjects dev     train + val = 8 subjects -> NB-039 candidate; the 4 public
                                                  test sessions stay held out
    --subjects all     all 10 public subjects   -> NO held-out public data remains
                                                  (final-fit option, not checkable)

Requires the NB-036 cache (with ``{split}_run``).  Deterministic; no seed.
"""

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
DEV = "cuda" if torch.cuda.is_available() else "cpu"

CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
SOLVER = ROOT / "tracks/bci_decoding/solvers/session_recentered_oas_logcov.py"
KEYS = ("cov", "y", "subject", "stream", "context", "onset", "run")
SPLITS = {"train": ("train",), "dev": ("train", "val"), "all": ("train", "val", "test")}


def load_solver_module():
    # Offline fitting uses only the model class.  Some lightweight local
    # checkouts omit the Benchopt helper package, whose CompetSolver base is
    # irrelevant here; provide that base solely for importing the module.
    if "benchmark_utils.base_solver" not in sys.modules:
        package = sys.modules.setdefault("benchmark_utils", types.ModuleType("benchmark_utils"))
        base_solver = types.ModuleType("benchmark_utils.base_solver")
        base_solver.CompetSolver = object
        sys.modules["benchmark_utils.base_solver"] = base_solver
        package.base_solver = base_solver
    spec = importlib.util.spec_from_file_location("nb037_solver", SOLVER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", choices=SPLITS, default="dev")
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--out", default=None, help="directory for weights.pt")
    ap.add_argument("--parity-with", default=None,
                    help="existing weights.pt to compare against (use with --subjects train)")
    ap.add_argument("--logreg-c", type=float, default=1e-3)
    ap.add_argument("--subject-balanced", action="store_true",
                    help="give every training participant equal total LR loss weight")
    args = ap.parse_args()
    out_dir = Path(args.out or ROOT / f"tracks/bci_decoding/outputs/NB-039/weights_{args.subjects}")
    if args.subjects == "all":
        print("WARNING: all 10 public subjects are used; no public held-out data "
              "remains to check this model.", flush=True)

    from sklearn.linear_model import LogisticRegression

    mod = load_solver_module()
    z = np.load(args.cache)
    d = {k: np.concatenate([z[f"{s}_{k}"] for s in SPLITS[args.subjects]]) for k in KEYS}
    order = np.lexsort((d["onset"], d["run"], d["stream"]))
    d = {k: v[order] for k, v in d.items()}
    n = len(d["y"])
    print(f"subjects {sorted(set(d['subject'].tolist()))}, windows {n}, "
          f"sessions {len(np.unique(d['stream']))}", flush=True)

    model = mod.SessionRecenteredOASLogCov(
        n_chans=d["cov"].shape[-1], n_times=480, n_classes=3, sfreq=120.0, device=DEV)
    covs = torch.as_tensor(d["cov"], dtype=torch.float64)   # == model.band_covariances output

    with torch.inference_mode():
        logs = torch.cat([mod._eig_apply(covs[i:i + 128].to(DEV), torch.log)
                          for i in range(0, n, 128)])
    model.m_train.copy_(logs.mean(dim=0).clone())
    del logs

    features = np.empty((n, model.feature_mean.numel()))
    previous = None
    with torch.inference_mode():
        for i in range(n):   # already in acquisition order, session by session
            if d["stream"][i] != previous:
                model.reset_state()
                previous = d["stream"][i]
            features[i] = model._step(covs[i].to(DEV)).cpu().numpy()
    model.reset_state()

    mean, std = features.mean(axis=0), features.std(axis=0) + 1e-6
    sample_weight = None
    if args.subject_balanced:
        sample_weight = np.empty(n, dtype=np.float64)
        for value in np.unique(d["subject"]):
            mask = d["subject"] == value
            sample_weight[mask] = 1.0 / mask.sum()
        sample_weight /= sample_weight.mean()
    head = LogisticRegression(C=args.logreg_c, max_iter=500).fit(
        (features - mean) / std, d["y"], sample_weight=sample_weight)
    with torch.no_grad():
        model.feature_mean.copy_(torch.as_tensor(mean))
        model.feature_std.copy_(torch.as_tensor(std))
        model.classifier.weight.copy_(torch.as_tensor(head.coef_))
        model.classifier.bias.copy_(torch.as_tensor(head.intercept_))
        model.standardizer_ready.fill_(True)
    print(f"[fit] train accuracy {head.score((features - mean) / std, d['y'], sample_weight=sample_weight):.4f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "weights.pt"
    torch.save(model.state_dict(), path)
    print("saved", path)

    if args.parity_with:
        ref = torch.load(args.parity_with, map_location="cpu", weights_only=True)
        new = {k: v.cpu() for k, v in model.state_dict().items()}
        print(f"parity vs {args.parity_with}")
        worst = 0.0
        for key in ref:
            if key not in new:
                print(f"  {key}: missing in new weights")
                worst = float("inf")
                continue
            diff = float((ref[key].double() - new[key].double()).abs().max())
            rel = diff / (float(ref[key].double().abs().max()) + 1e-12)
            worst = max(worst, rel)
            print(f"  {key:20s} max|diff| = {diff:.3e}  relative = {rel:.3e}")
        # lbfgs stops at a gradient tolerance, so the head is only reproducible
        # to ~1e-3 relative when the row order differs; the rest is exact.
        print("PARITY OK" if worst < 1e-2 else "PARITY MISMATCH: investigate before use")


if __name__ == "__main__":
    main()
