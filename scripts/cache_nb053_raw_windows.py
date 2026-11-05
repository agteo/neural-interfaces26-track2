"""Cache development raw EEG windows and metadata for temporal fusion screens."""
import importlib.util
import argparse
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tracks/bci_decoding/datasets"))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-test", action="store_true",
                        help="cache labelled public test windows for an all-public final fit")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    data_mod = load(ROOT / "tracks/bci_decoding/datasets/bci_studies.py", "bci")
    dataset = data_mod.Dataset.get_instance(study="dreyer2026proteus", batch_size=64, num_workers=0, subset="full")
    dataset.get_seed = lambda: 33
    loaders, _ = dataset._load(device="cpu")
    out = {}
    splits = ("train", "val", "test") if args.include_test else ("train", "val")
    for split in splits:
        xs=[]; ys=[]; subj=[]; rec=[]; stream=[]; context=[]; onset=[]
        # Training batches are shuffled; retain a BIDS run lookup so raw
        # windows can be joined exactly to the causal covariance cache.
        seg_ds = loaders[split].dataset
        run_of = {
            (int(seg_ds.record_id[i]), round(float(seg_ds.onset[i]), 4)):
            int(segment.trigger.to_dict()["run"])
            for i, segment in enumerate(seg_ds.seg_ds.segments)
        }
        for x,y,info in loaders[split]:
            xs.append(x.cpu().numpy().astype(np.float32)); ys.append(y.cpu().numpy()); subj.append(np.asarray(info["subject_id"])); rec.append(np.asarray(info["record_id"])); stream.append(np.asarray(info["stream_id"])); context.append(np.asarray(info.get("context_id", np.zeros(len(y))))); onset.append(np.asarray(info["onset"]))
        record = np.concatenate(rec); starts = np.concatenate(onset)
        out[f"{split}_x"] = np.concatenate(xs)
        out[f"{split}_y"] = np.concatenate(ys)
        out[f"{split}_subject"] = np.concatenate(subj)
        out[f"{split}_record"] = record
        out[f"{split}_stream"] = np.concatenate(stream)
        out[f"{split}_context"] = np.concatenate(context)
        out[f"{split}_onset"] = starts
        out[f"{split}_run"] = np.array([run_of[(int(r), round(float(o), 4))] for r, o in zip(record, starts)])
        print(split, out[f"{split}_x"].shape, flush=True)
    path = Path(args.out or ROOT / "tracks/bci_decoding/outputs/NB-053/raw_dev.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    print("saved", path)


if __name__ == "__main__": main()
