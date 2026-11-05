"""NB-043: P10 session-1 to sessions-2/3 diagnostic; no public-test access."""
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
OUT = ROOT / "tracks/bci_decoding/outputs/NB-043/results_nb043.csv"


def features(logc, cov, stream, reference, values, causal):
    n_features = logc.shape[1] * logc.shape[-1] * (logc.shape[-1] + 1) // 2
    out = np.empty((len(logc), n_features))
    for value in values:
        ref = reference.clone()
        for t, row in enumerate(np.flatnonzero(stream == value), 1):
            if causal:
                ref = ref + (logc[row] - ref) / (N0 + t)
            white = _eig_fn(ref, lambda x: torch.exp(-x / 2))
            out[row] = upper(matrix_log(white @ cov[row] @ white)).flatten().cpu().numpy()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(CACHE))
    parser.add_argument("--map", default=str(MAP))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    mapping = pd.read_csv(args.map)
    if mapping[["stream", "bids_session", "n_command_windows"]].duplicated().any():
        raise ValueError("P10 map must have one row per stream and session")
    dev = load_development(args.cache)
    for row in mapping.itertuples():
        found = ((dev["subject"] == row.subject) & (dev["stream"] == row.stream)).sum()
        if found != row.n_command_windows:
            raise ValueError(f"map count mismatch for stream {row.stream}: {found} != {row.n_command_windows}")
    logc = torch.as_tensor(log_cov_all(dev["cov"]), dtype=torch.float64, device=DEV)
    cov = torch.as_tensor(dev["cov"], dtype=torch.float64, device=DEV)
    session_of = dict(zip(mapping.stream, mapping.bids_session))
    p10_streams = set(mapping.stream)
    train = np.array([(s not in p10_streams) or session_of[s] == 1 for s in dev["stream"]])
    reference = logc[train].mean(0)
    rows = []
    for name, causal in {"causal": True, "static": False}.items():
        X_train = features(logc, cov, dev["stream"], reference, np.unique(dev["stream"][train]), causal)[train]
        for session in (2, 3):
            test_stream = mapping.loc[mapping.bids_session == session, "stream"].iloc[0]
            test = dev["stream"] == test_stream
            X_test = features(logc, cov, dev["stream"], reference, [test_stream], causal)[test]
            prediction, _ = fit_predict_proba(X_train, dev["y"][train], X_test)
            rows.append(dict(variant=name, p10_session=session, stream=int(test_stream), n=int(test.sum()), cell_mean_balanced_accuracy=cell_mean(dev["y"][test], prediction, dev["stream"][test], dev["context"][test])))
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame(rows); temp = out.with_suffix(".tmp"); rows.to_csv(temp, index=False); temp.replace(out)
    print(rows.to_string(index=False))


if __name__ == "__main__":
    main()
