"""Stateless per-window-normalized EEGNet control for NB-025.

This is the paired control for ``CausalNormEEGNet``: it uses the same
architecture, optimizer, epoch budget, and channel-wise window normalization,
but intentionally retains no information between streamed windows.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn
from braindecode.models import EEGNet

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark_utils.base_solver import CompetSolver


class WindowNormEEGNet(nn.Module):
    """Global EEGNet using only the current window's channel statistics."""

    def __init__(self, n_chans, n_times, n_classes, device, epsilon=1e-6):
        super().__init__()
        self.device = device
        self.epsilon = epsilon
        self.net = EEGNet(
            n_chans=n_chans,
            n_outputs=n_classes,
            n_times=n_times,
        ).to(device)

    def forward(self, X):
        mean = X.mean(dim=-1, keepdim=True)
        variance = X.var(dim=-1, keepdim=True, unbiased=False)
        X = (X - mean) / (variance + self.epsilon).sqrt()
        return self.net(X)

    def reset_state(self):
        """Explicit no-op: this control has no session-persistent state."""

    @torch.inference_mode()
    def predict(self, X):
        self.eval()
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        return self(X).argmax(dim=1)


class Solver(CompetSolver):

    name = "WindowNormEEGNet"
    requirements = ["pip::braindecode"]
    n_epochs = 20
    learning_rate = 1e-3

    def load_model(self, meta):
        model = WindowNormEEGNet(
            n_chans=meta["n_chans"],
            n_times=meta["n_times"],
            n_classes=meta["n_classes"],
            device=meta["device"],
        ).to(meta["device"])
        weights = meta["submission_dir"] / "weights.pt"
        if weights.exists() and self.train_loader is None:
            model.load_state_dict(torch.load(weights, map_location=meta["device"], weights_only=True))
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
            print(f"[resume] epoch {start_epoch} from {checkpoint}")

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
