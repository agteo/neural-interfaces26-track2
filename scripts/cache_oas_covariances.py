"""Cache per-window OAS band covariances for offline CV (NB-034 harness).

Also stores each window's BIDS ``run`` number (``{split}_run``) so that
sessions can be replayed in acquisition order (NB-036).

Runs the public PROTEUS train/val/test loaders once through the same
filter-bank + OAS estimator the submitted model uses (no standardizer, no
classifier), and writes ``(N, bands, C, C)`` covariances with window metadata
to an ``.npz``.  Everything downstream (log-Euclidean vs. tangent-space
features, band ablations, PCA, convex heads) is then pure numpy/sklearn.

    $env:TRACK2_DATA_DIR = "<data dir>"
    $env:NEURALBENCH_EXTRACT_CPUS = "1"
    python scripts/cache_oas_covariances.py --out tracks/bci_decoding/outputs/NB-034/oas_cov.npz
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tracks" / "bci_decoding" / "datasets"))


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "tracks" / "bci_decoding" / "outputs" / "NB-034" / "oas_cov.npz"))
    parser.add_argument("--seed", type=int, default=33)
    args = parser.parse_args()

    solver_mod = load_module(
        ROOT / "tracks/bci_decoding/solvers/filterbank_oas_logcov.py", "fb_oas")
    data_mod = load_module(
        ROOT / "tracks/bci_decoding/datasets/bci_studies.py", "bci_studies")

    dataset = data_mod.Dataset.get_instance(
        study="dreyer2026proteus", batch_size=64, num_workers=0, subset="full")
    dataset.get_seed = lambda: args.seed
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaders, meta = dataset._load(device=device)

    model = solver_mod.FilterBankOASLogCov(
        n_chans=meta["n_chans"], n_times=meta["n_times"], n_classes=3,
        sfreq=meta["sfreq"], device=device).to(device).eval()

    out = {}
    with torch.inference_mode():
        for split in ("train", "val", "test"):
            covs, ys, subj, rec, strm, ctx, onset = [], [], [], [], [], [], []
            # BIDS run number of every window, for acquisition-order (causal)
            # evaluation: the train loader is shuffled and its info carries no
            # run, so look it up from the segment triggers by (record, onset).
            seg_ds = loaders[split].dataset
            run_of = {
                (int(seg_ds.record_id[i]), round(float(seg_ds.onset[i]), 4)):
                    int(seg.trigger.to_dict()["run"])
                for i, seg in enumerate(seg_ds.seg_ds.segments)
            }
            for X, y, info in loaders[split]:
                X = X.float()
                X = X - X.mean(dim=-1, keepdim=True)
                spectrum = torch.fft.rfft(X, dim=-1)
                bands = []
                for mask in model.band_masks:
                    filtered = torch.fft.irfft(
                        spectrum * mask[None, None, :], n=X.shape[-1], dim=-1)
                    bands.append(model._oas_covariance(filtered))
                covs.append(torch.stack(bands, 1).cpu().numpy().astype(np.float32))
                ys.append(y.cpu().numpy())
                subj.append(np.asarray(info["subject_id"]))
                rec.append(np.asarray(info["record_id"]))
                strm.append(np.asarray(info["stream_id"]))
                ctx.append(np.asarray(info.get("context_id", np.zeros(len(y)))))
                onset.append(np.asarray(info["onset"]))
            if not covs:
                continue
            out[f"{split}_run"] = np.array([
                run_of[(int(r), round(float(o), 4))]
                for r, o in zip(np.concatenate(rec), np.concatenate(onset))])
            for key, parts in dict(cov=covs, y=ys, subject=subj, record=rec,
                                   stream=strm, context=ctx, onset=onset).items():
                out[f"{split}_{key}"] = np.concatenate(parts)
            print(split, out[f"{split}_cov"].shape,
                  "subjects", np.unique(out[f"{split}_subject"]).tolist(),
                  "streams", len(np.unique(out[f"{split}_stream"])), flush=True)
    out["bands"] = np.array(model.BANDS)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
