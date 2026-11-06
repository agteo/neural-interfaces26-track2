"""NB-074: fit the 12 causally aligned nets on all public EEG; save the alignment prior."""
import json, os, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb069_final_fit_nets import CACHE, SEED_OFFSETS, SPECS, train  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-074"
SEED_SHIFT = 500  # distinct seeds from the unaligned NB-069 fit


def main():
    z = np.load(CACHE); sp = ("train", "val", "test")
    cat = lambda k: np.concatenate([z[f"{s}_{k}"] for s in sp])
    x, y, subject, stream, run, onset = (cat(k) for k in ("x", "y", "subject", "stream", "run", "onset"))
    order = np.lexsort((onset, run, stream))  # acquisition order within each session
    x, y, subject, stream = x[order].astype(np.float32), y[order].astype(np.int64), subject[order], stream[order]
    prior = window_cov(x.astype(np.float64)).mean(0)
    xa = causal_align(x, stream, prior)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parts = OUT / "parts"; parts.mkdir(parents=True, exist_ok=True)
    nets, acc = {}, {}
    for name, (cls, wd, base) in SPECS.items():
        for i, off in enumerate(SEED_OFFSETS):
            key = f"{name}a{i}"; part = parts / f"{key}.pt"
            if part.exists():
                s = torch.load(part, map_location="cpu", weights_only=True); nets[key], acc[key] = s["state"], float(s["acc"])
            else:
                nets[key], acc[key] = train(cls, wd, base + SEED_SHIFT + off, xa, y, subject, 45, device)
                tmp = part.with_suffix(".tmp"); torch.save({"state": nets[key], "acc": acc[key]}, tmp); os.replace(tmp, part)
            print(key, f"train acc {acc[key]:.4f}", flush=True)
    tmp = OUT / "aligned.tmp"
    torch.save({"nets": nets, "prior": torch.from_numpy(prior)}, tmp); os.replace(tmp, OUT / "aligned.pt")
    (OUT / "aligned.json").write_text(json.dumps({"train_accuracy": acc, "n_windows": len(x)}, indent=2) + "\n")
    print("saved")


if __name__ == "__main__":
    main()
