"""NB-051: source-session SPD centering with causal target centering, LOSO."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from run_nb040_robust_session_reference_cv import DEV, _eig_fn, cell_mean, load_development, log_cov_all, upper

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-051/results_nb051.csv"
N0 = 30


def session_feature(cov, logc, reference):
    white = _eig_fn(reference, lambda x: torch.exp(-x / 2))
    return upper(_eig_fn(white @ cov @ white, torch.log)).flatten()


def weights(subject):
    out = np.empty(len(subject))
    for value in np.unique(subject):
        mask = subject == value; out[mask] = 1 / mask.sum()
    return out / out.mean()


def features(cov, logc, stream, m_global, streams, causal):
    n, b, c, _ = cov.shape
    out = np.empty((n, b * c * (c + 1) // 2))
    for value in streams:
        idx = np.flatnonzero(stream == value)
        if causal:
            t = torch.arange(1, len(idx) + 1, dtype=torch.float64, device=DEV).view(-1, 1, 1, 1)
            ref = (N0 * m_global.unsqueeze(0) + logc[idx].cumsum(0)) / (N0 + t)
            white = _eig_fn(ref, lambda x: torch.exp(-x / 2))
            out[idx] = upper(_eig_fn(white @ cov[idx] @ white, torch.log)).flatten(1).cpu().numpy()
        else:
            # Domain-specific source centering: each source session is moved to identity.
            ref = logc[idx].mean(0)
            out[idx] = torch.stack([session_feature(cov[i], logc[i], ref) for i in idx]).cpu().numpy()
    return out


def main():
    d = load_development(CACHE)
    cov = torch.as_tensor(d["cov"], dtype=torch.float64, device=DEV)
    logc = torch.as_tensor(log_cov_all(d["cov"]), dtype=torch.float64, device=DEV)
    scores = []
    for heldout in np.unique(d["subject"]):
        train = d["subject"] != heldout; held = ~train
        m_global = logc[train].mean(0)
        x_train = features(cov, logc, d["stream"], m_global, np.unique(d["stream"][train]), causal=False)[train]
        x_held = features(cov, logc, d["stream"], m_global, np.unique(d["stream"][held]), causal=True)[held]
        mean, std = x_train.mean(0), x_train.std(0) + 1e-6
        head = LogisticRegression(C=1e-3, max_iter=500).fit((x_train - mean) / std, d["y"][train], sample_weight=weights(d["subject"][train]))
        pred = head.predict((x_held - mean) / std)
        score = cell_mean(d["y"][held], pred, d["stream"][held], d["context"][held])
        scores.append(score); print(f"heldout={heldout} score={score:.4f}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(variant="source_static_target_causal", loso_cell_mean=np.mean(scores), loso_sd=np.std(scores, ddof=1), fold_scores=json.dumps([round(x,4) for x in scores]))]).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
