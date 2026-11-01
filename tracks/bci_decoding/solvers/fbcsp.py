"""Submission-safe filter-bank CSP classifier for NB-029.

Spatial filters are learned only from labelled public training windows. At
inference, each window is transformed independently with fixed filters and a
linear classifier; there is no session state, metadata, or test-time fitting.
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


class FilterBankCSP(nn.Module):
    """One-vs-rest CSP filters over fixed EEG bands plus a linear head."""

    BANDS = (
        (1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 20.0),
        (20.0, 30.0), (30.0, 45.0), (45.0, 70.0),
    )
    FILTERS_PER_CLASS = 2  # one low- and one high-eigenvalue CSP filter

    def __init__(self, n_chans, n_times, n_classes, sfreq, device, ridge=1e-4):
        super().__init__()
        self.device = device
        self.ridge = ridge
        self.n_classes = n_classes
        frequencies = torch.fft.rfftfreq(n_times, d=1.0 / float(sfreq))
        masks = [
            ((frequencies >= low) & (frequencies < high)).float()
            for low, high in self.BANDS
        ]
        self.register_buffer("band_masks", torch.stack(masks))
        n_filters = n_classes * self.FILTERS_PER_CLASS
        self.register_buffer(
            "spatial_filters", torch.zeros(len(self.BANDS), n_filters, n_chans)
        )
        n_features = len(self.BANDS) * n_filters
        self.register_buffer("feature_mean", torch.zeros(n_features))
        self.register_buffer("feature_std", torch.ones(n_features))
        self.register_buffer("filters_ready", torch.tensor(False))
        self.register_buffer("standardizer_ready", torch.tensor(False))
        self.classifier = nn.Linear(n_features, n_classes)

    def _band_signal(self, X, mask):
        X = X - X.mean(dim=-1, keepdim=True)
        spectrum = torch.fft.rfft(X, dim=-1)
        return torch.fft.irfft(
            spectrum * mask[None, None, :], n=X.shape[-1], dim=-1
        )

    def _trial_covariance(self, signal):
        covariance = signal @ signal.transpose(1, 2)
        covariance = covariance / max(signal.shape[-1] - 1, 1)
        trace = covariance.diagonal(dim1=1, dim2=2).sum(dim=1).clamp_min(self.ridge)
        return covariance / trace[:, None, None]

    def features(self, X):
        if not bool(self.filters_ready):
            raise RuntimeError("CSP filters must be fit before feature extraction")
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        all_features = []
        for band_idx, mask in enumerate(self.band_masks):
            filtered = self._band_signal(X, mask)
            projected = torch.einsum(
                "fc,bct->bft", self.spatial_filters[band_idx], filtered
            )
            variance = projected.square().mean(dim=-1).clamp_min(self.ridge)
            normalized_variance = variance / variance.sum(dim=1, keepdim=True)
            all_features.append(normalized_variance.clamp_min(self.ridge).log())
        return torch.cat(all_features, dim=1)

    def forward(self, X):
        if not bool(self.standardizer_ready):
            raise RuntimeError("Feature standardizer must be fit before classification")
        features = self.features(X)
        return self.classifier((features - self.feature_mean) / self.feature_std)

    @torch.inference_mode()
    def predict(self, X):
        self.eval()
        return self(X).argmax(dim=1)


class Solver(CompetSolver):
    """Train CSP on public labels, then export fixed inference artifacts."""

    name = "FilterBankCSP"
    n_epochs = 30
    learning_rate = 3e-3
    weight_decay = 1e-3

    def load_model(self, meta):
        model = FilterBankCSP(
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

    @staticmethod
    def _labels(y, device):
        labels = torch.as_tensor(y, device=device)
        return labels.argmax(dim=1) if labels.ndim > 1 else labels.long()

    @classmethod
    @torch.inference_mode()
    def _fit_csp_filters(cls, model, train_loader):
        n_bands = len(model.BANDS)
        n_chans = model.spatial_filters.shape[-1]
        sums = torch.zeros(
            n_bands, model.n_classes, n_chans, n_chans, device=model.device
        )
        counts = torch.zeros(n_bands, model.n_classes, device=model.device)
        for X, y, _info in train_loader:
            X = torch.as_tensor(X, dtype=torch.float32, device=model.device)
            labels = cls._labels(y, model.device)
            for band_idx, mask in enumerate(model.band_masks):
                covariance = model._trial_covariance(model._band_signal(X, mask))
                for class_idx in range(model.n_classes):
                    selected = covariance[labels == class_idx]
                    if selected.numel():
                        sums[band_idx, class_idx] += selected.sum(dim=0)
                        counts[band_idx, class_idx] += selected.shape[0]
        if bool((counts == 0).any()):
            raise RuntimeError("Every class needs at least one public training window")

        class_covariances = sums / counts[:, :, None, None]
        identity = torch.eye(n_chans, device=model.device)
        for band_idx in range(n_bands):
            for class_idx in range(model.n_classes):
                positive = class_covariances[band_idx, class_idx]
                negatives = torch.cat(
                    (class_covariances[band_idx, :class_idx],
                     class_covariances[band_idx, class_idx + 1:]),
                    dim=0,
                ).mean(dim=0)
                composite = positive + negatives + model.ridge * identity
                eigenvalues, eigenvectors = torch.linalg.eigh(composite)
                inv_sqrt = (
                    eigenvectors * eigenvalues.clamp_min(model.ridge).rsqrt()
                ) @ eigenvectors.transpose(0, 1)
                whitened_positive = inv_sqrt @ positive @ inv_sqrt
                whitened_positive = 0.5 * (
                    whitened_positive + whitened_positive.transpose(0, 1)
                )
                _values, vectors = torch.linalg.eigh(whitened_positive)
                # Fixed two-filter rule: the most and least class-selective axes.
                selected = torch.stack((vectors[:, 0], vectors[:, -1]), dim=1)
                filters = (inv_sqrt @ selected).transpose(0, 1)
                start = class_idx * model.FILTERS_PER_CLASS
                stop = start + model.FILTERS_PER_CLASS
                model.spatial_filters[band_idx, start:stop].copy_(filters)
        model.filters_ready.fill_(True)

    @staticmethod
    @torch.inference_mode()
    def _fit_standardizer(model, train_loader):
        total = None
        squared_total = None
        count = 0
        for X, _y, _info in train_loader:
            features = model.features(X)
            batch_size = features.shape[0]
            total = features.sum(dim=0) if total is None else total + features.sum(dim=0)
            squared_total = (
                features.square().sum(dim=0)
                if squared_total is None
                else squared_total + features.square().sum(dim=0)
            )
            count += batch_size
        if count == 0:
            raise RuntimeError("Cannot standardize an empty public training loader")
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
            self._fit_csp_filters(model, train_loader)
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
