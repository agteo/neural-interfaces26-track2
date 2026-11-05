"""NB-052: P10 chronology guard for NB-051 source-domain SPD centering."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from run_nb040_robust_session_reference_cv import DEV, cell_mean, load_development, log_cov_all
from run_nb051_source_domain_spd_cv import features, weights

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-052/p10_guard.csv"


def main():
    d = load_development(CACHE)
    cov = torch.as_tensor(d["cov"], dtype=torch.float64, device=DEV)
    logc = torch.as_tensor(log_cov_all(d["cov"]), dtype=torch.float64, device=DEV)
    train = (d["subject"] != 9) | (d["stream"] == 11)
    ref = logc[train].mean(0)
    x_train = features(cov, logc, d["stream"], ref, np.unique(d["stream"][train]), causal=False)[train]
    mean, std = x_train.mean(0), x_train.std(0) + 1e-6
    rows = []
    for name, sample_weight in (("ordinary", None), ("subject_balanced", weights(d["subject"][train]))):
        head = LogisticRegression(C=1e-3, max_iter=500).fit((x_train - mean) / std, d["y"][train], sample_weight=sample_weight)
        for session, stream in ((2, 12), (3, 13)):
            held = d["stream"] == stream
            x_held = features(cov, logc, d["stream"], ref, [stream], causal=True)[held]
            pred = head.predict((x_held - mean) / std)
            rows.append(dict(variant=name, p10_session=session, stream=stream,
                             cell_mean_balanced_accuracy=cell_mean(d["y"][held], pred, d["stream"][held], d["context"][held])))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
