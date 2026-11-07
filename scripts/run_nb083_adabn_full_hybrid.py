"""NB-083: causal AdaBN on every BatchNorm net family of hybrid H (sh, shB, fb; raw and aligned).

LOSO: retrains the six BatchNorm families per fold (3 seeds) and scores them plain and with
causal AdaBN at priors n0 in {10, 30, 100}.  Known configuration (P04/P10 sessions 2/3 held
out): re-scores the NB-079 global checkpoints the same way.  Resumable; atomic npz outputs.
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import DEV  # noqa: E402
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS, ShallowNet  # noqa: E402
from run_nb067_bandpower_diversity_cv import FBNet, WideShallow, znorm  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402
from run_nb079_known_participant_specialists import HELD_STREAMS, RAW_CACHE as RAW_ALL, load_all, predict, train_net  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-083"
NB079_PARTS = ROOT / "tracks/bci_decoding/outputs/NB-079/parts"
FAMILIES = {"sh": (ShallowNet, 1e-2, 6600), "shB": (WideShallow, 1e-2, 7700), "fb": (FBNet, 1e-2, 8800)}
PRIORS = (10, 30, 100)
dev = torch.device(DEV)


def causal_bn(f, bn, n0):
    """Normalise feature maps f (windows in acquisition order) with causal running statistics."""
    mu0 = bn.running_mean.view(1, -1, 1, 1); var0 = bn.running_var.view(1, -1, 1, 1)
    mu_w = f.mean((2, 3), keepdim=True); ex2_w = (f ** 2).mean((2, 3), keepdim=True)
    n = torch.arange(1, len(f) + 1, device=f.device, dtype=f.dtype).view(-1, 1, 1, 1)
    mean = (n0 * mu0 + mu_w.cumsum(0)) / (n0 + n)
    var = ((n0 * (var0 + mu0 ** 2) + ex2_w.cumsum(0)) / (n0 + n) - mean ** 2).clamp_min(1e-8)
    return (f - mean) / torch.sqrt(var + bn.eps) * bn.weight.view(1, -1, 1, 1) + bn.bias.view(1, -1, 1, 1)


def adabn_predict(model, x, stream, n0):
    out = np.zeros((len(x), 3))
    with torch.no_grad():
        for s in np.unique(stream):
            idx = np.where(stream == s)[0]
            xs = torch.cat([znorm(torch.from_numpy(x[idx[i:i + 128]]).to(dev))[:, None] for i in range(0, len(idx), 128)])
            if isinstance(model, FBNet):
                h = causal_bn(model.temporal(xs), model.bn1, n0)
                h = causal_bn(model.spatial(h), model.bn2, n0).squeeze(2)
                t = h.shape[-1] // model.chunks * model.chunks
                v = h[..., :t].reshape(h.shape[0], h.shape[1], model.chunks, -1).pow(2).mean(-1)
                logits = model.head(torch.log(v.clamp_min(1e-6)).flatten(1))
            else:  # ShallowNet / WideShallow
                h = causal_bn(model.spatial(model.temporal(xs)), model.bn, n0)
                logits = model.head(torch.log(model.pool(h ** 2).clamp_min(1e-6)).flatten(1))
            out[idx] = torch.softmax(logits, 1).cpu().numpy()
    return out


def score_all(name, d, raw, train_mask, held_mask, epochs, parts, from_nb079):
    path = OUT / f"probs_{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    aligned = causal_align(raw, d["stream"], window_cov(raw.astype(np.float64))[train_mask].mean(0))
    res = dict(y=d["y"][held_mask], stream=d["stream"][held_mask], context=d["context"][held_mask])
    st_held = d["stream"][held_mask]; w_train = group_weights(d["subject"][train_mask])
    for fam, (cls, wd, base) in FAMILIES.items():
        for suffix, x in (("", raw), ("a", aligned)):
            for i, off in enumerate(SEED_OFFSETS):
                key = f"{fam}{suffix}{i}"
                part = (NB079_PARTS / f"global_{key}.pt") if from_nb079 else (parts / f"{name}_{key}.pt")
                if part.exists():
                    state = torch.load(part, map_location="cpu", weights_only=True)
                else:
                    state = train_net(cls, wd, base + off + (0 if suffix else 50) + sum(map(ord, name)) % 97,
                                      x[train_mask], d["y"][train_mask], w_train, epochs, 1e-3, 64, dev)
                    tmp = part.with_suffix(".tmp"); torch.save(state, tmp); os.replace(tmp, part)
                model = cls(x.shape[1]).to(dev); model(torch.from_numpy(x[:2]).to(dev))
                model.load_state_dict(state); model.eval()
                res[key] = predict(cls, state, x[held_mask], dev)
                for n0 in PRIORS:
                    res[f"{key}_adabn{n0}"] = adabn_predict(model, x[held_mask], st_held, float(n0))
                print(name, key, flush=True)
    tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path); print("done", name, flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=45); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); parts = OUT / "parts"; parts.mkdir(exist_ok=True)
    d, raw = load_all(COV_CACHE, RAW_ALL); held = np.isin(d["stream"], HELD_STREAMS)
    score_all("known", d, raw, ~held, held, a.epochs, parts, from_nb079=True)
    del d, raw
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    for h in np.unique(d["subject"]):
        score_all(f"subject_{h}", d, raw, d["subject"] != h, d["subject"] == h, a.epochs, parts, from_nb079=False)


if __name__ == "__main__":
    main()
