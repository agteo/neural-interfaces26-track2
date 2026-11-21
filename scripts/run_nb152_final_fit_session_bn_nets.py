"""NB-152: final fit of the 18 NB-093 session-BatchNorm nets on all public EEG (second net set for NB-153).

The NB-148 package holds 24 nets: ms / sh / shB / fb x {raw, causally aligned} x 3 seeds (NB-069 + NB-074 fits,
mixed-session batches).  This fits a second, independently seeded set of the 18 BatchNorm nets (sh / shB / fb x
{raw, aligned} x 3 seeds) with NB-093's session-specific batches (every mini-batch from one session), 45 epochs,
lr 1e-3, NB-065/067 weight decay, subject-balanced loss weights: exactly the NB-093 recipe, on all 2,655 windows.
The multiscale net (ms) is not refit: NB-153 copies NB-148's ms nets into the second set.

Data and alignment as run_nb074_final_fit_aligned.py: NB-056 raw_all.npz, acquisition order within each session,
alignment prior = mean window covariance over all public windows, causal_align with the training N0 (30, as every
packaged net was trained).  Seeds: NB-093 formula base + offset + (0 aligned / 50 raw) + 1300, distinct from all
earlier fits.  Keys follow the package: '{fam}{i}' raw, '{fam}a{i}' aligned.

Output: tracks/bci_decoding/outputs/NB-152/nets.pt = {"nets": {key: state_dict}, "prior": tensor, ...} and .json
with train accuracies.  Resumable (one checkpoint per net in parts/, atomic).  GPU, about 10-20 min on the RTX 4060 Ti
(NB-093: 162 nets in about 1.5-2 h), about 2 GB RAM.
Usage: run_nb152_final_fit_session_bn_nets.py [--epochs 45]
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb069_final_fit_nets import CACHE, SEED_OFFSETS  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402
from run_nb083_adabn_full_hybrid import FAMILIES, dev  # noqa: E402
from run_nb093_session_bn_nets import train_session_bn_net  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-152"
SEED_SHIFT = 1300


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=45); a = ap.parse_args()
    print("device", dev, flush=True)
    z = np.load(CACHE); sp = ("train", "val", "test")
    cat = lambda k: np.concatenate([z[f"{s}_{k}"] for s in sp])
    x, y, subject, stream, run, onset = (cat(k) for k in ("x", "y", "subject", "stream", "run", "onset"))
    o = np.lexsort((onset, run, stream))                              # acquisition order within each session
    x, y, subject, stream = x[o].astype(np.float32), y[o].astype(np.int64), subject[o], stream[o]
    print(f"{len(x)} windows, {len(np.unique(stream))} sessions, {len(np.unique(subject))} subjects", flush=True)
    assert len(x) == 2655, len(x)
    prior = window_cov(x.astype(np.float64)).mean(0)
    xa = causal_align(x, stream, prior)
    w = group_weights(subject)
    parts = OUT / "parts"; parts.mkdir(parents=True, exist_ok=True)
    nets, acc = {}, {}
    for suffix, xx in (("", x), ("a", xa)):
        xx = np.ascontiguousarray(xx, dtype=np.float32)
        for fam, (cls, wd, base) in FAMILIES.items():
            for i, off in enumerate(SEED_OFFSETS):
                key = f"{fam}{suffix}{i}"; part = parts / f"{key}.pt"; t0 = time.time()
                if part.exists():
                    s = torch.load(part, map_location="cpu", weights_only=True); nets[key], acc[key] = s["state"], float(s["acc"])
                else:
                    seed = base + off + (0 if suffix else 50) + SEED_SHIFT
                    state = train_session_bn_net(cls, wd, seed, xx, y, w, stream, a.epochs, 1e-3, 64)
                    m = cls(xx.shape[1]).to(dev); m(torch.from_numpy(xx[:2]).to(dev)); m.load_state_dict(state); m.eval()
                    with torch.no_grad():
                        pred = torch.cat([m(torch.from_numpy(xx[k:k + 128]).to(dev)).argmax(1).cpu() for k in range(0, len(xx), 128)]).numpy()
                    nets[key], acc[key] = state, float((pred == y).mean())
                    tmp = part.with_suffix(".tmp"); torch.save({"state": state, "acc": acc[key]}, tmp); os.replace(tmp, part)
                print(f"{key} train acc {acc[key]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    assert len(nets) == 18, sorted(nets)
    tmp = OUT / "nets.tmp"
    torch.save({"nets": nets, "prior": torch.from_numpy(prior), "epochs": a.epochs, "n_windows": len(x)}, tmp); os.replace(tmp, OUT / "nets.pt")
    (OUT / "nets.json").write_text(json.dumps({"train_accuracy": acc, "n_windows": len(x), "epochs": a.epochs,
                                               "recipe": "NB-093 session batches", "seed_shift": SEED_SHIFT}, indent=2) + "\n")
    print("saved", OUT / "nets.pt")


if __name__ == "__main__":
    main()
