"""NB-040: robust causal covariance-reference update, LOSO only.

This script deliberately builds development data from the train and validation
arrays only.  It never reads a public-test array.  It compares the NB-036 base
with source-calibrated clipped innovations in the causal log-domain reference.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]

DEV = "cuda" if torch.cuda.is_available() else "cpu"

CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-040"
N0, C = 30, 1e-3
VARIANTS = {"base": None, "huber_q99": 0.99, "huber_q95": 0.95}
PRIMARY = "huber_q99"
EARLY = 20


def _eig_fn(covs, fn):
    """Apply ``fn`` to eigenvalues of batched symmetric matrices."""
    values, vectors = torch.linalg.eigh(covs)
    return (vectors * fn(values).unsqueeze(-2)) @ vectors.transpose(-1, -2)


def upper(mats):
    """Vectorize symmetric matrices with the tangent-space off-diagonal scale."""
    n_chans = mats.shape[-1]
    rows, cols = torch.triu_indices(n_chans, n_chans, device=mats.device)
    scale = torch.where(rows == cols, 1.0, 2.0 ** 0.5).to(mats)
    return mats[..., rows, cols] * scale


def cell_mean(y, prediction, stream, context):
    """Official metric: balanced accuracy averaged across stream/context cells."""
    cells = np.column_stack([stream, context])
    _, inverse = np.unique(cells, axis=0, return_inverse=True)
    scores = [balanced_accuracy_score(y[inverse == i], prediction[inverse == i])
              for i in range(inverse.max() + 1)]
    return float(np.mean(scores))


def matrix_log(cov):
    return _eig_fn(cov, torch.log)


def log_cov_all(cov):
    """Compute matrix logs in chunks without importing a public-test reader."""
    out = np.empty(cov.shape, dtype=np.float32)
    for start in range(0, len(cov), 256):
        value = torch.as_tensor(cov[start:start + 256], dtype=torch.float64, device=DEV)
        out[start:start + 256] = matrix_log(value).cpu().numpy()
    return out


def load_development(path):
    """Load only train/validation fields and restore acquisition order."""
    z = np.load(path)
    keys = ("cov", "y", "subject", "stream", "context", "onset", "run")
    n_train = len(z["train_y"])
    dev = {key: np.concatenate([z[f"train_{key}"], z[f"val_{key}"]]) for key in keys}
    dev["original_row"] = np.arange(len(dev["y"]), dtype=np.int64)
    # Source rows are already grouped by split; ordering must be explicit before
    # a causal session replay.
    order = np.lexsort((dev["onset"], dev["run"], dev["stream"]))
    dev = {key: value[order] for key, value in dev.items()}
    assert n_train + len(z["val_y"]) == len(dev["y"])
    for stream in np.unique(dev["stream"]):
        idx = np.flatnonzero(dev["stream"] == stream)
        key = dev["run"][idx] * 1e6 + dev["onset"][idx]
        assert np.all(np.diff(key) >= 0), f"stream {stream} is not in acquisition order"
    return dev


def position_in_session(stream):
    pos = np.empty(len(stream), dtype=np.int64)
    for value in np.unique(stream):
        idx = np.flatnonzero(stream == value)
        pos[idx] = np.arange(len(idx))
    return pos


def session_indices(stream, streams):
    return [np.flatnonzero(stream == value) for value in streams]


def base_distances(logc, stream, m_train, streams):
    """Innovation norms from source sessions, before their base update."""
    distances = []
    root_channels = logc.shape[-1] ** 0.5
    for idx in session_indices(stream, streams):
        reference = m_train.clone()
        for t, row in enumerate(idx, start=1):
            innovation = logc[row] - reference
            distances.append(torch.linalg.matrix_norm(innovation, dim=(-2, -1)) / root_channels)
            reference = reference + innovation / (N0 + t)
    return torch.stack(distances).cpu().numpy()


def source_scales(logc, stream, m_train, streams, quantile):
    if quantile is None:
        return None
    values = base_distances(logc, stream, m_train, streams)
    return np.maximum(np.quantile(values, quantile, axis=0), 1e-12)


def session_features(logc, cov, m_train, scales=None):
    """Featurize a single ordered session; all state is local to this call."""
    reference = m_train.clone()
    features, multipliers = [], []
    root_channels = logc.shape[-1] ** 0.5
    for t in range(len(logc)):
        innovation = logc[t] - reference
        if scales is None:
            multiplier = torch.ones(innovation.shape[0], dtype=innovation.dtype, device=innovation.device)
        else:
            distance = torch.linalg.matrix_norm(innovation, dim=(-2, -1)) / root_channels
            multiplier = torch.minimum(torch.ones_like(distance), scales / distance.clamp_min(1e-12))
        reference = reference + multiplier[:, None, None] * innovation / (N0 + t + 1)
        white = _eig_fn(reference, lambda value: torch.exp(-value / 2.0))
        tangent = matrix_log(white @ cov[t] @ white)
        features.append(upper(tangent).flatten())
        multipliers.append(multiplier)
    return torch.stack(features).cpu().numpy(), torch.stack(multipliers).cpu().numpy()


def featurize(logc, cov, stream, m_train, streams, scales):
    out = np.empty((len(logc), logc.shape[1] * (logc.shape[-1] * (logc.shape[-1] + 1) // 2)))
    multiplier = np.ones((len(logc), logc.shape[1]), dtype=np.float64)
    for idx in session_indices(stream, streams):
        feature, cap = session_features(logc[idx], cov[idx], m_train, scales)
        out[idx] = feature
        multiplier[idx] = cap
    return out, multiplier


def fit_predict_proba(X_train, y_train, X_test):
    mean, std = X_train.mean(0), X_train.std(0) + 1e-6
    head = LogisticRegression(C=C, max_iter=500).fit((X_train - mean) / std, y_train)
    probability = head.predict_proba((X_test - mean) / std)
    classes = head.classes_.astype(int)
    full = np.zeros((len(X_test), 3), dtype=np.float64)
    full[:, classes] = probability
    return full.argmax(1), full


def causal_order_check(logc, cov, m_train, scales):
    """Changing future inputs must not affect earlier feature-derived decisions."""
    n = min(8, len(logc))
    assert n >= 3, "need at least three windows for the causal-order check"
    original, _ = session_features(logc[:n], cov[:n], m_train, scales)
    changed_log, changed_cov = logc[:n].clone(), cov[:n].clone()
    changed_log[-1] = changed_log[-1] * 1.05
    changed_cov[-1] = changed_cov[-1] * 1.05
    changed, _ = session_features(changed_log, changed_cov, m_train, scales)
    assert np.allclose(original[:-1], changed[:-1], atol=1e-10), "future window changed earlier features"
    weights = np.arange(original.shape[1] * 3, dtype=np.float64).reshape(original.shape[1], 3)
    assert np.array_equal((original[:-1] @ weights).argmax(1), (changed[:-1] @ weights).argmax(1)), (
        "future window changed earlier predictions")


def atomic_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def summarize(path):
    data = pd.read_csv(path)
    base = np.array(json.loads(data.loc[data.variant == "base", "fold_scores"].iloc[0]))
    print(f"{'variant':12s} {'LOSO':>7s} {'d paired':>9s} {'SE':>6s} {'folds+':>7s} {'cap rate':>9s}")
    for _, row in data.iterrows():
        score = np.array(json.loads(row.fold_scores))
        difference = score - base
        se = difference.std(ddof=1) / np.sqrt(len(difference)) if row.variant != "base" else 0.0
        print(f"{row.variant:12s} {row.loso_cell_mean:7.4f} {difference.mean():+9.4f} {se:6.4f} "
              f"{int((difference > 0).sum()):>3d}/{len(difference)} {row.cap_rate:9.4f}")
    print(f"primary: {PRIMARY}; adoption requires +0.015, 6/8 folds, and SE <= 0.010")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(CACHE))
    parser.add_argument("--out", default=str(OUT_DIR / "results_nb040.csv"))
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    out_path = Path(args.out)
    if args.summary_only:
        summarize(out_path)
        return

    dev = load_development(args.cache)
    logc = log_cov_all(dev["cov"])
    logc = torch.as_tensor(logc, dtype=torch.float64, device=DEV)
    cov = torch.as_tensor(dev["cov"], dtype=torch.float64, device=DEV)
    subjects = np.unique(dev["subject"])
    positions = position_in_session(dev["stream"])
    print("dev subjects", subjects.tolist(), "windows", len(dev["y"]), flush=True)

    rows = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
    done = {row["variant"] for row in rows}
    for name in args.variants.split(","):
        if name not in VARIANTS:
            raise ValueError(f"unknown variant {name!r}; choose from {sorted(VARIANTS)}")
        oof_path = out_path.parent / f"oof_{name}.csv"
        if name in done and oof_path.exists():
            print(f"[resume] {name} already complete", flush=True)
            continue
        if name in done:
            rows = [row for row in rows if row["variant"] != name]
            done.remove(name)

        t0 = time.time()
        predicted = np.empty(len(dev["y"]), dtype=np.int64)
        probability = np.empty((len(dev["y"]), 3), dtype=np.float64)
        multipliers = np.ones((len(dev["y"]), logc.shape[1]), dtype=np.float64)
        folds = []
        for heldout in subjects:
            train = dev["subject"] != heldout
            test = ~train
            train_streams = np.unique(dev["stream"][train])
            test_streams = np.unique(dev["stream"][test])
            m_train = logc[train].mean(0)
            scales_np = source_scales(logc, dev["stream"], m_train, train_streams, VARIANTS[name])
            scales = None if scales_np is None else torch.as_tensor(scales_np, dtype=torch.float64, device=DEV)
            if heldout == subjects[0]:
                first_session = np.flatnonzero(dev["stream"] == train_streams[0])
                causal_order_check(logc[first_session], cov[first_session], m_train, scales)
            X_train, cap_train = featurize(logc, cov, dev["stream"], m_train, train_streams, scales)
            X_test, cap_test = featurize(logc, cov, dev["stream"], m_train, test_streams, scales)
            pred, prob = fit_predict_proba(X_train[train], dev["y"][train], X_test[test])
            predicted[test], probability[test], multipliers[test] = pred, prob, cap_test[test]
            folds.append(cell_mean(dev["y"][test], pred, dev["stream"][test], dev["context"][test]))

        hit = predicted == dev["y"]
        early, late = positions < EARLY, positions >= EARLY
        cap = multipliers < (1.0 - 1e-12)
        oof = pd.DataFrame({
            "original_row": dev["original_row"], "subject": dev["subject"], "stream": dev["stream"],
            "context": dev["context"], "run": dev["run"], "onset": dev["onset"],
            "position_in_session": positions, "y": dev["y"], "prediction": predicted,
            "p0": probability[:, 0], "p1": probability[:, 1], "p2": probability[:, 2],
            "cap_rate_window": cap.mean(1), "mean_multiplier_window": multipliers.mean(1),
        })
        atomic_csv(oof, oof_path)
        row = dict(
            variant=name, quantile=VARIANTS[name], n0=N0, C=C,
            loso_cell_mean=float(np.mean(folds)), loso_sd=float(np.std(folds, ddof=1)),
            loso_pooled_cells=cell_mean(dev["y"], predicted, dev["stream"], dev["context"]),
            acc_early=float(hit[early].mean()), acc_late=float(hit[late].mean()),
            cell_mean_early=cell_mean(dev["y"][early], predicted[early], dev["stream"][early], dev["context"][early]),
            cell_mean_late=cell_mean(dev["y"][late], predicted[late], dev["stream"][late], dev["context"][late]),
            cap_rate=float(cap.mean()), mean_multiplier=float(multipliers.mean()),
            fold_scores=json.dumps([round(value, 4) for value in folds]), seconds=round(time.time() - t0, 1),
        )
        rows.append(row)
        atomic_csv(pd.DataFrame(rows), out_path)
        print({key: round(value, 4) if isinstance(value, float) else value for key, value in row.items() if key != "fold_scores"}, flush=True)
    summarize(out_path)


if __name__ == "__main__":
    main()
