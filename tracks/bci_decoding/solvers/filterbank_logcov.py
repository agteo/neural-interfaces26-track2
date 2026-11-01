"""Submission-safe filter-bank log-covariance classifier for NB-026.

This model uses a different representation from EEGNet: each current window
is projected into fixed frequency bands, converted to regularized spatial
covariance matrices, mapped with a log-Euclidean transform, and classified by
a learned linear head. It has no session state and uses no metadata.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_utils.base_solver import CompetSolver


class FilterBankLogCov(nn.Module):
    """Fixed spectral filters + log-covariance features + linear classifier."""

    BANDS = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 20.0),
             (20.0, 30.0), (30.0, 45.0), (45.0, 70.0))

    def __init__(self, n_chans, n_times, n_classes, sfreq, device, ridge=1e-4):
        super().__init__()
        self.device = device
        self.ridge = ridge
        frequencies = torch.fft.rfftfreq(n_times, d=1.0 / float(sfreq))
        masks = [((frequencies >= low) & (frequencies < high)).float()
                 for low, high in self.BANDS]
        self.register_buffer("band_masks", torch.stack(masks))
        upper = torch.triu_indices(n_chans, n_chans)
        self.register_buffer("upper_rows", upper[0])
        self.register_buffer("upper_cols", upper[1])
        n_features = len(self.BANDS) * len(upper[0])
        self.register_buffer("feature_mean", torch.zeros(n_features))
        self.register_buffer("feature_std", torch.ones(n_features))
        self.register_buffer("standardizer_ready", torch.tensor(False))
        self.classifier = nn.Linear(n_features, n_classes).to(device)

    def features(self, X):
        """Return log-Euclidean upper-triangle features for current windows."""
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        X = X - X.mean(dim=-1, keepdim=True)
        spectrum = torch.fft.rfft(X, dim=-1)
        all_features = []
        identity = torch.eye(X.shape[1], device=X.device, dtype=X.dtype)
        for mask in self.band_masks:
            filtered = torch.fft.irfft(
                spectrum * mask[None, None, :], n=X.shape[-1], dim=-1
            )
            covariance = filtered @ filtered.transpose(1, 2)
            covariance = covariance / max(filtered.shape[-1] - 1, 1)
            covariance = covariance + self.ridge * identity[None]
            eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
            log_covariance = (
                eigenvectors * eigenvalues.clamp_min(self.ridge).log().unsqueeze(-2)
            ) @ eigenvectors.transpose(1, 2)
            all_features.append(log_covariance[:, self.upper_rows, self.upper_cols])
        return torch.cat(all_features, dim=1)

    def forward(self, X):
        features = self.features(X)
        if not bool(self.standardizer_ready):
            raise RuntimeError("Feature standardizer must be fit before classification")
        return self.classifier((features - self.feature_mean) / self.feature_std)

    @torch.inference_mode()
    def predict(self, X):
        self.eval()
        return self(X).argmax(dim=1)


class Solver(CompetSolver):

    name = "FilterBankLogCov"
    n_epochs = 30
    learning_rate = 3e-3
    weight_decay = 1e-3

    def load_model(self, meta):
        model = FilterBankLogCov(
            n_chans=meta["n_chans"],
            n_times=meta["n_times"],
            n_classes=meta["n_classes"],
            sfreq=meta["sfreq"],
            device=meta["device"],
        ).to(meta["device"])
        weights = meta["submission_dir"] / "weights.pt"
        if weights.exists() and self.train_loader is None:
            model.load_state_dict(torch.load(weights, map_location=meta["device"], weights_only=True))
        return model

    @staticmethod
    @torch.inference_mode()
    def _fit_standardizer(model, train_loader):
        total = None
        squared_total = None
        count = 0
        for X, _y, _info in train_loader:
            features = model.features(X)
            batch = features.shape[0]
            total = features.sum(dim=0) if total is None else total + features.sum(dim=0)
            squared_total = (features.square().sum(dim=0) if squared_total is None
                             else squared_total + features.square().sum(dim=0))
            count += batch
        if count == 0:
            raise RuntimeError("Cannot fit a feature standardizer on an empty train loader")
        mean = total / count
        variance = (squared_total / count - mean.square()).clamp_min(1e-6)
        model.feature_mean.copy_(mean)
        model.feature_std.copy_(variance.sqrt())
        model.standardizer_ready.fill_(True)

    def fit(self, model, train_loader):
        checkpoint = self.meta["submission_dir"] / "training_state.pt"
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        start_epoch = 0
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location=self.device, weights_only=True)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start_epoch = int(state["epoch"]) + 1
            print(f"[resume] epoch {start_epoch} from {checkpoint}")
        else:
            self._fit_standardizer(model, train_loader)

        loss_fn = nn.CrossEntropyLoss()
        for epoch in range(start_epoch, self.n_epochs):
            model.train()
            for X, y, _info in train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(X), y)
                loss.backward()
                optimizer.step()
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict()},
                checkpoint,
            )
            print(f"[epoch {epoch + 1}/{self.n_epochs}] loss={float(loss):.5f}")

    def save_model(self, model, path):
        torch.save(model.state_dict(), Path(path) / "weights.pt")
