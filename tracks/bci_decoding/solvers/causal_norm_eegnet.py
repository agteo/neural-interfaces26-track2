"""Causal-normalized EEGNet for Track 2's streamed inference contract.

The classifier is global: ``predict`` sees only EEG, never participant or
session metadata. During inference it keeps channel-wise running statistics
for the current session only. The streaming evaluator deep-copies the model
and calls ``reset_state`` at every new session, which clears those statistics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn
from braindecode.models import EEGNet

# Benchopt dynamically loads solvers. Resolve the repository's shared package
# explicitly because Git materialized the track-local symlink as text on this
# Windows checkout.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_utils.base_solver import CompetSolver


class CausalNormEEGNet(nn.Module):
    """EEGNet with permitted current-session channel normalization."""

    def __init__(self, n_chans, n_times, n_classes, device, epsilon=1e-6):
        super().__init__()
        self.device = device
        self.epsilon = epsilon
        self.net = EEGNet(
            n_chans=n_chans,
            n_outputs=n_classes,
            n_times=n_times,
        ).to(device)
        self.register_buffer("running_mean", torch.zeros(1, n_chans, 1))
        self.register_buffer("running_var", torch.ones(1, n_chans, 1))
        self.register_buffer("windows_seen", torch.zeros((), dtype=torch.long))

    @staticmethod
    def _window_normalize(X, epsilon):
        mean = X.mean(dim=-1, keepdim=True)
        variance = X.var(dim=-1, keepdim=True, unbiased=False)
        return (X - mean) / (variance + epsilon).sqrt()

    def forward(self, X):
        """Training path: independent window normalization, no state update."""
        return self.net(self._window_normalize(X, self.epsilon))

    def reset_state(self):
        """Clear all mutable adaptation state at a session boundary."""
        self.running_mean.zero_()
        self.running_var.fill_(1.0)
        self.windows_seen.zero_()

    @torch.no_grad()
    def _causal_normalize(self, X):
        """Update from the current window, then normalize that same window.

        The evaluator invokes ``predict`` chronologically with batch size one.
        Supporting a larger batch here is conservative: each row is processed
        in its supplied order and never observes a later row.
        """
        normalized = []
        for window in X.split(1, dim=0):
            current_mean = window.mean(dim=-1, keepdim=True)
            current_var = window.var(dim=-1, keepdim=True, unbiased=False)
            seen = int(self.windows_seen.item())
            # Use an exact running average for the first 16 windows, then an
            # EMA. This stabilizes the start of a session while still tracking
            # slow within-session amplitude drift.
            rate = 1.0 / min(seen + 1, 16)
            if seen == 0:
                self.running_mean.copy_(current_mean)
                self.running_var.copy_(current_var.clamp_min(self.epsilon))
            else:
                self.running_mean.lerp_(current_mean, rate)
                self.running_var.lerp_(current_var.clamp_min(self.epsilon), rate)
            self.windows_seen.add_(1)
            normalized.append(
                (window - self.running_mean) / (self.running_var + self.epsilon).sqrt()
            )
        return torch.cat(normalized, dim=0)

    @torch.inference_mode()
    def predict(self, X):
        self.eval()
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        logits = self.net(self._causal_normalize(X))
        return logits.argmax(dim=1)


class Solver(CompetSolver):

    name = "CausalNormEEGNet"
    requirements = ["pip::braindecode"]
    n_epochs = 20
    learning_rate = 1e-3

    def load_model(self, meta):
        model = CausalNormEEGNet(
            n_chans=meta["n_chans"],
            n_times=meta["n_times"],
            n_classes=meta["n_classes"],
            device=meta["device"],
        ).to(meta["device"])
        weights = meta["submission_dir"] / "weights.pt"
        if weights.exists() and self.train_loader is None:
            model.load_state_dict(torch.load(weights, map_location=meta["device"], weights_only=True))
            model.reset_state()
        return model

    def fit(self, model, train_loader):
        checkpoint = self.meta["submission_dir"] / "training_state.pt"
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        start_epoch = 0
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location=self.device, weights_only=True)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            start_epoch = int(state["epoch"]) + 1
            model.reset_state()
            print(f"[resume] epoch {start_epoch} from {checkpoint}")

        loss_fn = nn.CrossEntropyLoss()
        for epoch in range(start_epoch, self.n_epochs):
            model.train()
            for X, y, _info in train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(X), y)
                loss.backward()
                optimizer.step()
            # Full optimizer/model state makes an interrupted local training
            # run resumable. It is not a required submission artifact.
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict()},
                checkpoint,
            )
            print(f"[epoch {epoch + 1}/{self.n_epochs}] loss={float(loss):.5f}")
        model.reset_state()

    def save_model(self, model, path):
        model.reset_state()
        torch.save(model.state_dict(), Path(path) / "weights.pt")
