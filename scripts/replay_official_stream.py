"""Replay a packaged submission through the organiser's streaming evaluator on the local cache.

Uses the kit's ``benchmark_utils.streaming.predict_streams`` (from ``.personal-publish``) and the
same cell-mean metric as ``objective.py``, with the runtime subject split drawn at the given
seed (Codabench warm-up uses seed 42; the local development cache used 33).  Read-only.
"""
import argparse, importlib.util, sys
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / ".personal-publish"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tracks/bci_decoding/datasets"))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod); return mod


# The kit's streaming evaluator, loaded by path so the repo's shimmed benchmark_utils.nb_task stays in use.
predict_streams = load(KIT / "benchmark_utils/streaming.py", "kit_streaming").predict_streams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", default=str(ROOT / "submissions/NB-084-hybrid-adabn"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    data_mod = load(ROOT / "tracks/bci_decoding/datasets/bci_studies.py", "bci")
    dataset = data_mod.Dataset.get_instance(study="dreyer2026proteus", batch_size=64, num_workers=0, subset="full")
    dataset.get_seed = lambda: a.seed
    loaders, meta = dataset._load(device="cpu")
    sub = load(Path(a.package) / "submission.py", "submission")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = sub.Solver().load_model(dict(device=device, submission_dir=Path(a.package), n_chans=41, n_times=480,
                                         n_classes=3, sfreq=120))
    y_true, y_pred, info = predict_streams(model, loaders["test"])
    y_true, y_pred = np.asarray(y_true).reshape(-1), np.asarray(y_pred).reshape(-1)
    ctx = info.get("context_id", np.zeros(len(y_true), np.int64)); st = np.asarray(info["stream_id"])
    cells = np.stack([st, ctx], 1); _, inv = np.unique(cells, axis=0, return_inverse=True)
    cell = [balanced_accuracy_score(y_true[inv == i], y_pred[inv == i]) for i in range(inv.max() + 1)]
    print(f"seed {a.seed}: test subjects {sorted(set(np.asarray(info['subject_id']).tolist()))}, streams {sorted(set(st.tolist()))}, "
          f"n={len(y_true)}, cells={len(cell)}")
    print(f"  cell-mean balanced accuracy {np.mean(cell):.4f}; pooled balanced {balanced_accuracy_score(y_true, y_pred):.4f}; "
          f"accuracy {np.mean(y_true == y_pred):.4f}")
    for s in sorted(set(st.tolist())):
        m = st == s
        print(f"  stream {s}: n={m.sum()} acc={np.mean(y_true[m] == y_pred[m]):.4f} subject={set(np.asarray(info['subject_id'])[m].tolist())}")


if __name__ == "__main__":
    main()
