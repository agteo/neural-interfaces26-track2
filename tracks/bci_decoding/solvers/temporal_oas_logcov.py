"""NB-033: full-window plus fixed temporal-view OAS log-covariance features."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

SOLVER_DIR = Path(__file__).resolve().parent
if str(SOLVER_DIR) not in sys.path:
    sys.path.insert(0, str(SOLVER_DIR))

from filterbank_oas_logcov import (
    FilterBankOASLogCov,
    Solver as FilterBankOASLogCovSolver,
)


class TemporalOASLogCov(FilterBankOASLogCov):
    """Retain full OAS features and add fixed early/middle/late views."""

    N_VIEWS = 4  # full window, then its three non-overlapping thirds

    def __init__(self, n_chans, n_times, n_classes, sfreq, device, ridge=1e-4):
        super().__init__(n_chans, n_times, n_classes, sfreq, device, ridge)
        self.sfreq = float(sfreq)
        n_base_features = len(self.BANDS) * len(self.upper_rows)
        n_features = self.N_VIEWS * n_base_features
        # Replace the base representation's standardizer and head for four views.
        self.feature_mean = torch.zeros(n_features, device=device)
        self.feature_std = torch.ones(n_features, device=device)
        self.classifier = nn.Linear(n_features, n_classes).to(device)

    def _view_features(self, X):
        """OAS log-covariance features for one fixed portion of each window."""
        X = X - X.mean(dim=-1, keepdim=True)
        spectrum = torch.fft.rfft(X, dim=-1)
        # Views create their masks dynamically, so explicitly place the
        # frequency grid alongside the CUDA/CPU input batch.
        frequencies = torch.fft.rfftfreq(
            X.shape[-1], d=1.0 / self.sfreq, device=X.device
        )
        all_features = []
        for low, high in self.BANDS:
            mask = ((frequencies >= low) & (frequencies < high)).to(X.dtype)
            filtered = torch.fft.irfft(
                spectrum * mask[None, None, :], n=X.shape[-1], dim=-1
            )
            covariance = self._oas_covariance(filtered)
            eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
            log_covariance = (
                eigenvectors
                * eigenvalues.clamp_min(self.ridge).log().unsqueeze(-2)
            ) @ eigenvectors.transpose(1, 2)
            all_features.append(log_covariance[:, self.upper_rows, self.upper_cols])
        return torch.cat(all_features, dim=1)

    def features(self, X):
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        n_times = X.shape[-1]
        third = n_times // 3
        if third < 2:
            raise ValueError("Temporal OAS features require at least six samples")
        views = (
            X,
            X[..., :third],
            X[..., third:2 * third],
            X[..., 2 * third:],
        )
        return torch.cat([self._view_features(view) for view in views], dim=1)


class Solver(FilterBankOASLogCovSolver):
    """Same public-data training procedure as OAS, with four fixed views."""

    name = "TemporalOASLogCov"

    def load_model(self, meta):
        model = TemporalOASLogCov(
            n_chans=meta["n_chans"],
            n_times=meta["n_times"],
            n_classes=meta["n_classes"],
            sfreq=meta["sfreq"],
            device=meta["device"],
        ).to(meta["device"])
        weights = meta["submission_dir"] / "weights.pt"
        if weights.exists() and self.train_loader is None:
            model.load_state_dict(
                torch.load(weights, map_location=meta["device"], weights_only=True)
            )
        return model
