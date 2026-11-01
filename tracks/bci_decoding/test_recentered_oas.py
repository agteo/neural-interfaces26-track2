"""Checks for the NB-037 solver: causality, reset, and agreement with NB-036.

Synthetic data only (no dataset, no training).  Run with either
``python tracks/bci_decoding/test_recentered_oas.py`` (no pytest needed) or
``pytest tracks/bci_decoding/test_recentered_oas.py``.
"""

import copy
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent / "solvers"))

from session_recentered_oas_logcov import (  # noqa: E402
    SessionRecenteredOASLogCov, _eig_apply)

N_CHANS, N_TIMES, N_CLASSES = 8, 480, 3


def make_model():
    torch.manual_seed(0)
    model = SessionRecenteredOASLogCov(N_CHANS, N_TIMES, N_CLASSES, 120.0, "cpu")
    with torch.no_grad():
        model.classifier.weight.normal_(std=0.01)
        model.standardizer_ready.fill_(True)
    return model


def windows(n, seed=1):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, N_CHANS, N_TIMES, generator=gen)


def vectorised_reference(model, X):
    """NB-036 formula (cumsum over the session) on the same covariances."""
    cov = model.band_covariances(X)                      # (n, B, C, C)
    logc = _eig_apply(cov, torch.log)
    t = torch.arange(1, len(X) + 1, dtype=cov.dtype).view(-1, 1, 1, 1)
    m = (model.N0 * model.m_train + logc.cumsum(0)) / (model.N0 + t)
    white = _eig_apply(m, lambda v: torch.exp(-v / 2))
    tangent = _eig_apply(white @ cov @ white, torch.log)
    f = tangent[:, :, model.upper_rows, model.upper_cols] * model.feature_scale
    return f.flatten(1)


def test_incremental_matches_vectorised_causal_formula():
    model = make_model()
    X = windows(12)
    expected = vectorised_reference(model, X)
    covs = model.band_covariances(X)
    got = torch.stack([model._step(c) for c in covs])
    assert torch.allclose(got, expected, atol=1e-8)


def test_window_t_ignores_future_windows():
    model = make_model()
    X = windows(10)
    full = torch.stack([model._step(c) for c in model.band_covariances(X)])
    model.reset_state()
    head = torch.stack([model._step(c) for c in model.band_covariances(X[:6])])
    assert torch.allclose(full[:6], head, atol=1e-10)


def test_reset_state_and_deepcopy_isolation():
    model = make_model()
    X = windows(7)
    first = [int(model.predict(x[None])) for x in X]
    after_use = copy.deepcopy(model)           # carries the used state
    after_use.reset_state()
    again = [int(after_use.predict(x[None])) for x in X]
    fresh = copy.deepcopy(make_model())
    fresh_pred = [int(fresh.predict(x[None])) for x in X]
    assert again == fresh_pred
    model.reset_state()
    assert [int(model.predict(x[None])) for x in X] == first


def test_state_not_in_weights():
    names = set(make_model().state_dict())
    assert "m_train" in names
    assert not any("log_sum" in n or "count" in n for n in names)


def test_unfit_model_refuses_to_predict():
    model = SessionRecenteredOASLogCov(N_CHANS, N_TIMES, N_CLASSES, 120.0, "cpu")
    try:
        model.predict(windows(1))
    except RuntimeError:
        return
    raise AssertionError("an unfit model must raise RuntimeError")


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as err:  # noqa: BLE001 - report every failure
                failed += 1
                print(f"FAIL {name}: {err!r}")
    sys.exit(1 if failed else 0)
