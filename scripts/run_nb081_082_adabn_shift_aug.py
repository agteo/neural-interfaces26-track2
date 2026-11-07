"""NB-081 (causal AdaBN at inference) and NB-082 (session-shift augmentation) for Shallow nets.

For each LOSO fold over the eight development subjects, and for the known-participant
configuration (P04/P10 sessions 2/3 held out, as NB-079), trains Shallow nets on raw and
causally aligned input with two recipes:
  B    = NB-075 channel dropout 0.15 + Gaussian noise 0.1 (reference),
  Baug = B + random spatial mixing, per-sample time roll (session-shift augmentation).
Every net is scored twice: plain, and with causal AdaBN (BatchNorm statistics replaced by a
running same-session estimate blended with the training statistics, n0 = 30, reset per
stream).  The known configuration additionally re-scores the NB-079 global sh/sha/shB/shBa
checkpoints with AdaBN.  Resumable; per-fold npz written atomically.
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import DEV  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS, ShallowNet  # noqa: E402
from run_nb067_bandpower_diversity_cv import WideShallow  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402
from run_nb079_known_participant_specialists import HELD_STREAMS, RAW_CACHE as RAW_ALL, load_all  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-081"
NB079_PARTS = ROOT / "tracks/bci_decoding/outputs/NB-079/parts"
N0_BN, MIX_SCALE, MAX_ROLL = 30.0, 0.10, 24
dev = torch.device(DEV)


def znorm(x):
    x = x - x.mean(-1, keepdim=True)
    return x / x.std(-1, keepdim=True).clamp_min(1e-6)


class ShiftShallow(ShallowNet):
    def __init__(self, c, aug=False, p_chan=0.15, noise=0.1):
        super().__init__(c); self.aug, self.p_chan, self.noise = aug, p_chan, noise

    def forward(self, x):
        if self.training and self.aug:
            n, c, t = x.shape
            mix = torch.eye(c, device=x.device) + MIX_SCALE * torch.randn(n, c, c, device=x.device) / c ** 0.5
            x = mix @ x
            shifts = torch.randint(-MAX_ROLL, MAX_ROLL + 1, (n,), device=x.device)
            idx = (torch.arange(t, device=x.device)[None, :] - shifts[:, None]) % t
            x = torch.gather(x, 2, idx[:, None, :].expand(n, c, t))
        x = znorm(x)
        if self.training:
            x = x * (torch.rand(x.shape[0], x.shape[1], 1, device=x.device) > self.p_chan).float()
            x = x + self.noise * torch.randn_like(x)
        x = self.bn(self.spatial(self.temporal(x[:, None])))
        return self.head(self.drop(torch.log(self.pool(x ** 2).clamp_min(1e-6)).flatten(1)))


def train(cls, kw, seed, x, y, subject, epochs):
    torch.manual_seed(seed); np.random.seed(seed)
    model = cls(x.shape[1], **kw).to(dev); model(torch.from_numpy(x[:2]).to(dev))
    w = group_weights(subject).astype(np.float32)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)), torch.from_numpy(w)),
                        batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2); model.train()
    for _ in range(epochs):
        for xb, yb, wb in loader:
            loss = (nn.functional.cross_entropy(model(xb.to(dev)), yb.to(dev), reduction="none") * wb.to(dev)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); return model


def plain_predict(model, x):
    out = []
    with torch.no_grad():
        for s in range(0, len(x), 128):
            out.append(torch.softmax(model(torch.from_numpy(x[s:s + 128]).to(dev)), 1).cpu().numpy())
    return np.concatenate(out)


def adabn_predict(model, x, stream):
    """Causal AdaBN for Shallow-type nets (temporal, spatial, bn, pool, drop, head)."""
    bn = model.bn; out = np.zeros((len(x), 3))
    mu0 = bn.running_mean.view(1, -1, 1, 1); var0 = bn.running_var.view(1, -1, 1, 1)
    g = bn.weight.view(1, -1, 1, 1); b = bn.bias.view(1, -1, 1, 1)
    with torch.no_grad():
        for s in np.unique(stream):
            idx = np.where(stream == s)[0]
            f = torch.cat([model.spatial(model.temporal(znorm(torch.from_numpy(x[idx[i:i + 128]]).to(dev))[:, None]))
                           for i in range(0, len(idx), 128)])                  # (n, F, 1, T), acquisition order
            mu_w = f.mean((2, 3), keepdim=True); ex2_w = (f ** 2).mean((2, 3), keepdim=True)
            n = torch.arange(1, len(idx) + 1, device=dev, dtype=f.dtype).view(-1, 1, 1, 1)
            mean = (N0_BN * mu0 + mu_w.cumsum(0)) / (N0_BN + n)
            ex2 = (N0_BN * (var0 + mu0 ** 2) + ex2_w.cumsum(0)) / (N0_BN + n)
            var = (ex2 - mean ** 2).clamp_min(1e-8)
            h = (f - mean) / torch.sqrt(var + bn.eps) * g + b
            logits = model.head(torch.log(model.pool(h ** 2).clamp_min(1e-6)).flatten(1))
            out[idx] = torch.softmax(logits, 1).cpu().numpy()
    return out


def run_config(name, d, raw, train_mask, held_mask, epochs, parts, extra=None):
    path = OUT / f"probs_{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    aligned = causal_align(raw, d["stream"], window_cov(raw.astype(np.float64))[train_mask].mean(0))
    res = dict(y=d["y"][held_mask], stream=d["stream"][held_mask], context=d["context"][held_mask])
    st_held = d["stream"][held_mask]
    for suffix, x in (("", raw), ("a", aligned)):
        for variant, aug in (("B", False), ("Baug", True)):
            for i, off in enumerate(SEED_OFFSETS):
                key = f"{variant}{suffix}{i}"; part = parts / f"{name}_{key}.pt"
                model = ShiftShallow(x.shape[1], aug=aug).to(dev); model(torch.from_numpy(x[:2]).to(dev))
                if part.exists():
                    model.load_state_dict(torch.load(part, map_location="cpu", weights_only=True)); model.eval()
                else:
                    model = train(ShiftShallow, dict(aug=aug), 6500 + off + (0 if suffix else 50) + (7 if aug else 0) + sum(map(ord, name)) % 97,
                                  x[train_mask], d["y"][train_mask], d["subject"][train_mask], epochs)
                    tmp = part.with_suffix(".tmp"); torch.save({k: v.cpu() for k, v in model.state_dict().items()}, tmp); os.replace(tmp, part)
                res[key] = plain_predict(model, x[held_mask]); res[key + "_adabn"] = adabn_predict(model, x[held_mask], st_held)
                print(name, key, flush=True)
    if extra:  # re-score NB-079 global checkpoints with AdaBN (known configuration only)
        for fam, cls in (("sh", ShallowNet), ("shB", WideShallow)):
            for suffix, x in (("", raw), ("a", aligned)):
                for i in range(3):
                    key = f"{fam}{suffix}{i}"; part = NB079_PARTS / f"global_{key}.pt"
                    if not part.exists():
                        continue
                    model = cls(x.shape[1]).to(dev); model(torch.from_numpy(x[:2]).to(dev))
                    model.load_state_dict(torch.load(part, map_location="cpu", weights_only=True)); model.eval()
                    res[f"nb079_{key}"] = plain_predict(model, x[held_mask]); res[f"nb079_{key}_adabn"] = adabn_predict(model, x[held_mask], st_held)
        print(name, "nb079 rescored", flush=True)
    tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
    print("done", name, flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=45); ap.add_argument("--skip-loso", action="store_true")
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True); parts = OUT / "parts"; parts.mkdir(exist_ok=True)
    # known-participant configuration (identical training set to NB-079)
    d, raw = load_all(COV_CACHE, RAW_ALL)
    held = np.isin(d["stream"], HELD_STREAMS)
    run_config("known", d, raw, ~held, held, a.epochs, parts, extra=True)
    del d, raw
    if a.skip_loso:
        return
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    for h in np.unique(d["subject"]):
        run_config(f"subject_{h}", d, raw, d["subject"] != h, d["subject"] == h, a.epochs, parts)


if __name__ == "__main__":
    main()
