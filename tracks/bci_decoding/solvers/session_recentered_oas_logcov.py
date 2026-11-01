"""NB-037: OAS filter-bank log-covariance with causal within-session re-centering.

The validated NB-036 primary (``ai_causal_n30``) as a self-contained Track 2
solver.  Per window and frequency band: OAS-shrunk covariance ``C_t``; a
running reference ``m_t`` built from the current and earlier windows of the
*same session* only, blended with the training mean through ``N0`` pseudo
windows; whitening ``W_t = exp(-m_t / 2)``; features ``upper(log(W_t C_t W_t))``;
fixed standardizer and a linear head.

    m_t = (N0 * m_train + sum_{s<=t} log C_s) / (N0 + t)

The only mutable state is ``(_log_sum, _count)``.  ``reset_state()`` clears it,
so each session, evaluated on a fresh ``copy.deepcopy`` of the model, starts
from the training prior.  Nothing but the EEG window is read; there are no
labels, metadata, downloads or writes at inference.

Training is deterministic and seed-free: features of the training sessions are
produced by the same causal ``_step`` in acquisition order (BIDS run, then
onset), then a standardizer and an L2 logistic regression (C=1e-3, as
cross-validated in NB-034/036) are fit and copied into ``nn.Linear``.  Everything
the submission needs is in this one file plus ``weights.pt``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_utils.base_solver import CompetSolver


def _eig_apply(mats, fn):
    """Apply ``fn`` to the eigenvalues of batched symmetric matrices."""
    values, vectors = torch.linalg.eigh(mats)
    return (vectors * fn(values).unsqueeze(-2)) @ vectors.transpose(-1, -2)


class SessionRecenteredOASLogCov(nn.Module):
    """Causal re-centred OAS filter-bank log-covariance classifier."""

    BANDS = (
        (1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 20.0),
        (20.0, 30.0), (30.0, 45.0), (45.0, 70.0),
    )
    N0 = 30  # pseudo-windows of the training prior (pre-declared in NB-036)

    def __init__(self, n_chans, n_times, n_classes, sfreq, device, ridge=1e-4):
        super().__init__()
        self.device = device
        self.ridge = ridge
        frequencies = torch.fft.rfftfreq(n_times, d=1.0 / float(sfreq))
        masks = [
            ((frequencies >= low) & (frequencies < high)).float()
            for low, high in self.BANDS
        ]
        self.register_buffer("band_masks", torch.stack(masks))
        upper = torch.triu_indices(n_chans, n_chans)
        self.register_buffer("upper_rows", upper[0])
        self.register_buffer("upper_cols", upper[1])
        n_bands = len(self.BANDS)
        n_features = n_bands * len(upper[0])
        self.register_buffer(
            "feature_scale",
            torch.where(upper[0] == upper[1],
                        torch.ones((), dtype=torch.float64),
                        torch.full((), 2.0 ** 0.5, dtype=torch.float64)))
        self.register_buffer(
            "m_train", torch.zeros(n_bands, n_chans, n_chans, dtype=torch.float64))
        self.register_buffer("feature_mean", torch.zeros(n_features, dtype=torch.float64))
        self.register_buffer("feature_std", torch.ones(n_features, dtype=torch.float64))
        self.register_buffer("standardizer_ready", torch.tensor(False))
        self.classifier = nn.Linear(n_features, n_classes, dtype=torch.float64)
        self.to(device)
        self.reset_state()

    # ----- per-session state (plain attributes: not part of weights.pt) -----
    def reset_state(self):
        self._log_sum = torch.zeros_like(self.m_train)
        self._count = 0

    # ----- representation -------------------------------------------------
    def _oas_covariance(self, filtered):
        """Analytic Oracle Approximating Shrinkage covariance (Chen et al.)."""
        n_times = max(filtered.shape[-1] - 1, 1)
        covariance = (filtered @ filtered.transpose(1, 2)) / n_times
        n_chans = covariance.shape[-1]
        trace = covariance.diagonal(dim1=1, dim2=2).sum(dim=1)
        trace_sq = covariance.square().sum(dim=(1, 2))
        eye = torch.eye(n_chans, device=filtered.device, dtype=filtered.dtype)[None]
        scaled_identity = (trace[:, None, None] / n_chans) * eye
        numerator = (1.0 - 2.0 / n_chans) * trace_sq + trace.square()
        denominator = (n_times + 1.0 - 2.0 / n_chans) * (
            trace_sq - trace.square() / n_chans)
        alpha = torch.where(
            denominator > 1e-12, numerator / denominator,
            torch.ones_like(denominator)).clamp(0.0, 1.0)
        covariance = ((1.0 - alpha)[:, None, None] * covariance
                      + alpha[:, None, None] * scaled_identity)
        return covariance + self.ridge * eye

    def band_covariances(self, X):
        """(B, C, T) EEG -> (B, bands, C, C) float64 OAS covariances."""
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        X = X - X.mean(dim=-1, keepdim=True)
        spectrum = torch.fft.rfft(X, dim=-1)
        bands = []
        for mask in self.band_masks:
            filtered = torch.fft.irfft(
                spectrum * mask[None, None, :], n=X.shape[-1], dim=-1)
            bands.append(self._oas_covariance(filtered))
        return torch.stack(bands, dim=1).double()

    def _step(self, cov):
        """Consume one window's (bands, C, C) covariances; return its features.

        Updates the session state with this window (current + earlier only).
        """
        self._log_sum = self._log_sum + _eig_apply(cov, torch.log)
        self._count += 1
        reference = (self.N0 * self.m_train + self._log_sum) / (self.N0 + self._count)
        white = _eig_apply(reference, lambda v: torch.exp(-v / 2.0))
        tangent = _eig_apply(white @ cov @ white, torch.log)
        features = tangent[:, self.upper_rows, self.upper_cols] * self.feature_scale
        return features.flatten()

    def forward(self, X):
        if not bool(self.standardizer_ready):
            raise RuntimeError("Model must be fit before classification")
        covariances = self.band_covariances(X)
        # Windows are consumed in order, so a batch is causal too.
        features = torch.stack([self._step(c) for c in covariances])
        return self.classifier((features - self.feature_mean) / self.feature_std)

    @torch.inference_mode()
    def predict(self, X):
        self.eval()
        return self(X).argmax(dim=1)


class Solver(CompetSolver):
    """Deterministic fit: causal training features, standardizer, LR(C=1e-3)."""

    name = "SessionRecenteredOASLogCov"
    logreg_c = 1e-3

    def load_model(self, meta):
        model = SessionRecenteredOASLogCov(
            n_chans=meta["n_chans"], n_times=meta["n_times"],
            n_classes=meta["n_classes"], sfreq=meta["sfreq"],
            device=meta["device"])
        weights = meta["submission_dir"] / "weights.pt"
        if weights.exists() and self.train_loader is None:
            model.load_state_dict(
                torch.load(weights, map_location=meta["device"], weights_only=True))
        model.reset_state()
        return model

    @staticmethod
    def _run_numbers(train_loader, record, onset):
        """BIDS run of every training window, to replay sessions in order.

        Local training only: reads the loader's segment triggers.  The
        shuffled train loader carries no run in its ``info``.
        """
        windows = train_loader.dataset
        run_of = {
            (int(windows.record_id[i]), round(float(windows.onset[i]), 4)):
                int(seg.trigger.to_dict()["run"])
            for i, seg in enumerate(windows.seg_ds.segments)
        }
        return np.array([run_of[(int(r), round(float(o), 4))]
                         for r, o in zip(record, onset)])

    def fit(self, model, train_loader):
        from sklearn.linear_model import LogisticRegression

        covs, labels, stream, record, onset = [], [], [], [], []
        with torch.inference_mode():
            for X, y, info in train_loader:
                covs.append(model.band_covariances(X).cpu())
                labels.append(y.cpu().numpy())
                stream.append(np.asarray(info["stream_id"]))
                record.append(np.asarray(info["record_id"]))
                onset.append(np.asarray(info["onset"]))
        if not covs:
            raise RuntimeError("Cannot fit on an empty train loader")
        covs = torch.cat(covs)
        labels, stream = np.concatenate(labels), np.concatenate(stream)
        record, onset = np.concatenate(record), np.concatenate(onset)
        run = self._run_numbers(train_loader, record, onset)

        with torch.inference_mode():
            logs = torch.stack([_eig_apply(c.to(model.device), torch.log) for c in covs])
        model.m_train.copy_(logs.mean(dim=0).clone())
        del logs

        # Training features come from the exact inference path, session by
        # session in acquisition order, each from a fresh state.
        order = np.lexsort((onset, run, stream))
        features = np.empty((len(labels), model.feature_mean.numel()))
        with torch.inference_mode():
            previous = None
            for i in order:
                if stream[i] != previous:
                    model.reset_state()
                    previous = stream[i]
                features[i] = model._step(covs[i].to(model.device)).cpu().numpy()
        model.reset_state()

        mean, std = features.mean(axis=0), features.std(axis=0) + 1e-6
        head = LogisticRegression(C=self.logreg_c, max_iter=500).fit(
            (features - mean) / std, labels)
        with torch.no_grad():
            model.feature_mean.copy_(torch.as_tensor(mean))
            model.feature_std.copy_(torch.as_tensor(std))
            model.classifier.weight.copy_(torch.as_tensor(head.coef_))
            model.classifier.bias.copy_(torch.as_tensor(head.intercept_))
            model.standardizer_ready.fill_(True)
        print(f"[fit] {len(labels)} windows, {len(np.unique(stream))} sessions, "
              f"train accuracy {head.score((features - mean) / std, labels):.4f}")

    def save_model(self, model, path):
        torch.save(model.state_dict(), Path(path) / "weights.pt")
