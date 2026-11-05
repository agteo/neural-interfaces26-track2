"""NB-041: diagnostic-only audit of NB-040 base out-of-fold predictions.

This module reads train/validation cache arrays only.  It never fits a head or
loads a public-test array.  Its outputs describe failure modes and do not select
or package a model.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

from run_nb040_robust_session_reference_cv import (
    DEV, N0, load_development, log_cov_all, source_scales,
)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
OOF = ROOT / "tracks/bci_decoding/outputs/NB-040/oof_base.csv"
OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-041"


def atomic_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def cell_mean(frame):
    scores = []
    for _, cell in frame.groupby(["stream", "context"]):
        scores.append(balanced_accuracy_score(cell.y, cell.prediction))
    return float(np.mean(scores))


def position_bin(position):
    return np.select([position < 20, position < 50], ["00-19", "20-49"], default="50+")


def reference_diagnostics(logc, stream, subject):
    """Replay the frozen base reference for every held-out-subject session."""
    n_windows, n_bands = logc.shape[:2]
    mean_innovation = np.empty(n_windows)
    mean_step = np.empty(n_windows)
    max_ratio = np.empty(n_windows)
    for heldout in np.unique(subject):
        train = subject != heldout
        training_streams = np.unique(stream[train])
        m_train = logc[train].mean(0)
        scales = torch.as_tensor(
            source_scales(logc, stream, m_train, training_streams, 0.99),
            dtype=torch.float64, device=DEV,
        )
        for value in np.unique(stream[~train]):
            idx = np.flatnonzero(stream == value)
            reference = m_train.clone()
            for t, row in enumerate(idx, start=1):
                innovation = logc[row] - reference
                distance = torch.linalg.matrix_norm(innovation, dim=(-2, -1)) / (logc.shape[-1] ** 0.5)
                step = innovation / (N0 + t)
                mean_innovation[row] = float(distance.mean().cpu())
                mean_step[row] = float(torch.linalg.matrix_norm(step, dim=(-2, -1)).mean().cpu())
                max_ratio[row] = float((distance / scales).max().cpu())
                reference = reference + step
    return mean_innovation, mean_step, max_ratio


def class_summary(frame, by_subject=False):
    groups = ["y"] if not by_subject else ["subject", "y"]
    rows = []
    for key, group in frame.groupby(groups):
        if not by_subject:
            # Pandas currently yields a one-item tuple for ``groupby(["y"])``.
            label = int(key[0] if isinstance(key, tuple) else key)
            subject = None
        else:
            subject, label = int(key[0]), int(key[1])
        scope = frame if subject is None else frame[frame.subject == subject]
        rows.append({
            "subject": subject, "class": label, "n": len(group),
            "recall": float((group.prediction == label).mean()),
            "predicted_frequency": float((scope.prediction == label).mean()),
            "mean_winning_probability": float(group[["p0", "p1", "p2"]].max(axis=1).mean()),
        })
    return pd.DataFrame(rows)


def metric_summary(frame, groups):
    rows = []
    for key, group in frame.groupby(groups, dropna=False):
        key = (key,) if not isinstance(key, tuple) else key
        row = dict(zip(groups, key))
        row.update({
            "n": len(group), "accuracy": float((group.y == group.prediction).mean()),
            "cell_mean_balanced_accuracy": cell_mean(group),
            "mean_confidence": float(group[["p0", "p1", "p2"]].max(axis=1).mean()),
            "outlier_rate_q99": float((group.max_ratio_q99 > 1.0).mean()),
            "mean_innovation": float(group.mean_innovation.mean()),
            "mean_reference_step": float(group.mean_reference_step.mean()),
        })
        for label in range(3):
            subset = group[group.y == label]
            row[f"recall_{label}"] = float((subset.prediction == label).mean()) if len(subset) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(path, frame, class_rows, position_rows, outlier_rows):
    overall = (frame.y == frame.prediction).mean()
    early = position_rows.loc[position_rows.position_bin == "00-19"].iloc[0]
    late = position_rows.loc[position_rows.position_bin == "50+"].iloc[0]
    normal = outlier_rows.loc[outlier_rows.outlier_q99 == "<=1"].iloc[0]
    outlier = outlier_rows.loc[outlier_rows.outlier_q99 == ">1"].iloc[0]
    lines = [
        "# NB-041 OOF failure-mode audit", "",
        "This report is descriptive only. It does not select or package a model.", "",
        f"- OOF windows: {len(frame)}; overall accuracy: {overall:.4f}.",
        f"- Position 00-19 accuracy: {early.accuracy:.4f}; 50+ accuracy: {late.accuracy:.4f}.",
        f"- q99-normal accuracy: {normal.accuracy:.4f}; q99-outlier accuracy: {outlier.accuracy:.4f}.",
        "", "## Class recall", "",
        class_rows[class_rows.subject.isna()].to_string(index=False), "",
        "## Interpretation boundary", "",
        "Use these summaries to formulate one new pre-registered hypothesis. Do not use them to tune NB-040 or select a submission.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=str(CACHE))
    parser.add_argument("--oof", default=str(OOF))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    dev = load_development(args.cache)
    oof = pd.read_csv(args.oof).sort_values("original_row").reset_index(drop=True)
    expected = np.sort(dev["original_row"])
    if not np.array_equal(oof.original_row.to_numpy(), expected):
        raise ValueError("OOF original_row values do not match the development cache")
    dev_order = np.argsort(dev["original_row"])
    logc = torch.as_tensor(log_cov_all(dev["cov"]), dtype=torch.float64, device=DEV)
    innovation, step, ratio = reference_diagnostics(logc, dev["stream"], dev["subject"])
    ordered = dev_order
    oof["position_bin"] = position_bin(oof.position_in_session.to_numpy())
    oof["mean_innovation"] = innovation[ordered]
    oof["mean_reference_step"] = step[ordered]
    oof["max_ratio_q99"] = ratio[ordered]
    oof["outlier_q99"] = np.where(oof.max_ratio_q99 > 1.0, ">1", "<=1")
    atomic_csv(oof, out_dir / "window_diagnostics.csv")
    classes = pd.concat([class_summary(oof), class_summary(oof, by_subject=True)], ignore_index=True)
    positions = metric_summary(oof, ["position_bin"])
    streams = metric_summary(oof, ["subject", "stream"])
    outliers = metric_summary(oof, ["outlier_q99"])
    atomic_csv(classes, out_dir / "class_summary.csv")
    atomic_csv(positions, out_dir / "position_summary.csv")
    atomic_csv(streams, out_dir / "stream_summary.csv")
    atomic_csv(outliers, out_dir / "outlier_summary.csv")
    write_report(out_dir / "report.md", oof, classes, positions, outliers)
    print(f"wrote NB-041 diagnostic report to {out_dir}")


if __name__ == "__main__":
    main()
