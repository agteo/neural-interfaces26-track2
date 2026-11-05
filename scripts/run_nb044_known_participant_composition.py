"""NB-044: P10 session-1 training-composition diagnostic; no public-test data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_nb040_robust_session_reference_cv import (
    C, DEV, N0, _eig_fn, cell_mean, fit_predict_proba, load_development,
    log_cov_all, matrix_log, upper,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
MAP = ROOT / "experiments/configs/NB-043-p10-stream-map.csv"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-044/results_nb044.csv"


def features(logc, cov, stream, reference, values):
    n_features = logc.shape[1] * logc.shape[-1] * (logc.shape[-1] + 1) // 2
    out = np.empty((len(logc), n_features))
    for value in values:
        ref = reference.clone()
        for t, row in enumerate(np.flatnonzero(stream == value), 1):
            ref = ref + (logc[row] - ref) / (N0 + t)
            white = _eig_fn(ref, lambda x: torch.exp(-x / 2))
            out[row] = upper(matrix_log(white @ cov[row] @ white)).flatten().cpu().numpy()
    return out


def recalls(y, prediction):
    return {f"recall_{label}": float((prediction[y == label] == label).mean()) for label in range(3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(CACHE))
    parser.add_argument("--map", default=str(MAP))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    mapping = pd.read_csv(args.map)
    expected = {1: 11, 2: 12, 3: 13}
    actual = dict(zip(mapping.bids_session.astype(int), mapping.stream.astype(int)))
    if actual != expected:
        raise ValueError(f"unexpected P10 session map: {actual}; expected {expected}")
    dev = load_development(args.cache)
    for row in mapping.itertuples():
        count = int(((dev["subject"] == row.subject) & (dev["stream"] == row.stream)).sum())
        if count != row.n_command_windows:
            raise ValueError(f"map count mismatch for stream {row.stream}: {count} != {row.n_command_windows}")

    logc = torch.as_tensor(log_cov_all(dev["cov"]), dtype=torch.float64, device=DEV)
    cov = torch.as_tensor(dev["cov"], dtype=torch.float64, device=DEV)
    p10_s1, test_streams = expected[1], [expected[2], expected[3]]
    non_p10 = dev["subject"] != 9
    p10_s1_mask = dev["stream"] == p10_s1
    compositions = {
        "global_without_p10": non_p10,
        "global_with_p10_s1": non_p10 | p10_s1_mask,
        "p10_s1_only": p10_s1_mask,
    }
    rows = []
    for name, train in compositions.items():
        reference = logc[train].mean(0)
        X_train = features(logc, cov, dev["stream"], reference, np.unique(dev["stream"][train]))[train]
        for session, test_stream in zip((2, 3), test_streams):
            test = dev["stream"] == test_stream
            X_test = features(logc, cov, dev["stream"], reference, [test_stream])[test]
            prediction, _ = fit_predict_proba(X_train, dev["y"][train], X_test)
            row = dict(variant=name, p10_session=session, stream=test_stream, n=int(test.sum()),
                       cell_mean_balanced_accuracy=cell_mean(dev["y"][test], prediction,
                                                            dev["stream"][test], dev["context"][test]))
            row.update(recalls(dev["y"][test], prediction))
            rows.append(row)
    results = pd.DataFrame(rows)
    mean = results.groupby("variant", as_index=False).agg(
        n_sessions=("p10_session", "count"),
        n=("n", "sum"),
        cell_mean_balanced_accuracy=("cell_mean_balanced_accuracy", "mean"),
        recall_0=("recall_0", "mean"),
        recall_1=("recall_1", "mean"),
        recall_2=("recall_2", "mean"),
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    pd.concat([results.assign(scope="session"), mean.assign(scope="mean")], ignore_index=True).to_csv(temporary, index=False)
    temporary.replace(output)
    print(results.to_string(index=False))
    print("\nMean across P10 sessions 2/3")
    print(mean.to_string(index=False))


if __name__ == "__main__":
    main()
