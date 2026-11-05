"""NB-049: P10 session-transfer guard for inverse-subject weighted LR."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from run_nb040_robust_session_reference_cv import DEV, cell_mean, load_development, log_cov_all, featurize

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-049/p10_guard.csv"


def weights(subject):
    out = np.empty(len(subject))
    for value in np.unique(subject):
        mask = subject == value; out[mask] = 1 / mask.sum()
    return out / out.mean()


def fit_predict(x, y, subject, held):
    mean, std = x.mean(0), x.std(0) + 1e-6
    head = LogisticRegression(C=1e-3, max_iter=500).fit((x - mean) / std, y,
                                                          sample_weight=weights(subject))
    return head.predict((held - mean) / std)


def main():
    d = load_development(CACHE)
    logc = torch.as_tensor(log_cov_all(d["cov"]), dtype=torch.float64, device=DEV)
    cov = torch.as_tensor(d["cov"], dtype=torch.float64, device=DEV)
    # Validated P10 map: stream 11=session1, 12=session2, 13=session3.
    train = (d["subject"] != 9) | (d["stream"] == 11)
    ref = logc[train].mean(0)
    x_train = featurize(logc, cov, d["stream"], ref, np.unique(d["stream"][train]), None)[0][train]
    rows = []
    for session, stream in ((2, 12), (3, 13)):
        held = d["stream"] == stream
        x_held = featurize(logc, cov, d["stream"], ref, [stream], None)[0][held]
        for name, sample_weight in (("ordinary", None), ("subject_balanced", weights(d["subject"][train]))):
            mean, std = x_train.mean(0), x_train.std(0) + 1e-6
            head = LogisticRegression(C=1e-3, max_iter=500).fit((x_train - mean) / std, d["y"][train], sample_weight=sample_weight)
            pred = head.predict((x_held - mean) / std)
            rows.append(dict(variant=name, p10_session=session, stream=stream,
                             cell_mean_balanced_accuracy=cell_mean(d["y"][held], pred, d["stream"][held], d["context"][held])))
    out = Path(OUT); out.parent.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
