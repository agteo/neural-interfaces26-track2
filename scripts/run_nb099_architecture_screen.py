"""NB-099: screen four untried braindecode architectures as members of the NB-087 fusion.

Since NB-087, every lever has been worth about +-0.01 (NB-088 to NB-098a): the shallow / filter-bank
family is at its ceiling, and NB-094 showed that more nets of the same kind add nothing.  NB-097b showed
+0.075 LOSO is locked behind label quality, so a model with DIFFERENT errors is the remaining source of
new information (as a fusion member now, and as a pseudo-labeller later).

Architectures (braindecode 1.8.1, n_chans 41, n_outputs 3, n_times 480, sfreq 120; all output logits):
  Deep4Net (0.29 M params), ATCNet (0.06 M), EEGInceptionMI (4.4 M), IFNet (0.014 M).
Input: per-window per-channel z-score (as our nets), raw (unaligned) windows only.
Training as NB-083: units = known configuration (P04/P10 sessions 2/3 held out) + the eight LOSO folds;
45 epochs, AdamW lr 1e-3, weight decay 1e-2, batch 64, subject-balanced loss weights; 2 seeds.
Inference: plain, and causal AdaBN n0 30 applied generically to every BatchNorm1d/2d layer (running
sums carried across chunks inside a stream, reset per stream).

Scoring (per architecture; reference NB-087 from the saved NB-083 / NB-065 / NB-072 / NB-079 outputs):
  - alone (AdaBN 30, seed mean) vs the NB-083 net average alone;
  - PRIMARY: fusion member: nets part = (6 NB-083 family averages + this architecture) / 7, then
    0.4 covbal + 0.1 ms/msa + 0.5 nets, prior equalisation gamma 1, n0 30 (NB-087);
  - error overlap with the NB-083 net average: fraction right-where-ref-wrong / wrong-where-ref-right.
Pre-declared gate per architecture on the PRIMARY (paired per unit; pass if either holds):
  A: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
  B: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.
Four architectures are tested, so a single pass is confirmed in NB-100 (more seeds, aligned input)
before it can be packaged.

Resumable: one checkpoint per net in outputs/NB-099/parts and one npz per (unit, architecture), atomic.
"""
import argparse, copy, os, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import braindecode.models as bm  # noqa: E402
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE  # noqa: E402
from run_nb079_known_participant_specialists import HELD_STREAMS, RAW_CACHE as RAW_ALL, load_all  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-099"
ARCHS = {"deep4": ("Deep4Net", 9100), "atc": ("ATCNet", 9200), "incep": ("EEGInceptionMI", 9300), "ifnet": ("IFNet", 9400)}
SEEDS = (0, 17)
EPOCHS, LR, WD, BATCH, N0, CHUNK = 45, 1e-3, 1e-2, 64, 30.0, 64
KNOWN = ("P04 s2", "P04 s3", "P10 s2", "P10 s3")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ZNet(nn.Module):
    """Per-window, per-channel z-score, then the braindecode model (logits)."""
    def __init__(self, arch):
        super().__init__()
        self.net = getattr(bm, ARCHS[arch][0])(n_chans=41, n_outputs=3, n_times=480, sfreq=120.0)

    def forward(self, x):
        x = x - x.mean(-1, keepdim=True)
        return self.net(x / x.std(-1, keepdim=True).clamp_min(1e-6))


class CausalBN(nn.Module):
    """BatchNorm with causal per-stream statistics: prior = running stats (weight n0), then the
    per-window means of every window seen so far in this stream (state carried across chunks)."""
    def __init__(self, bn, n0):
        super().__init__(); self.bn, self.n0 = bn, n0; self.reset()

    def reset(self):
        self.s1 = self.s2 = None; self.n = 0

    def forward(self, x):
        shape = (1, -1) + (1,) * (x.dim() - 2); red = tuple(range(2, x.dim()))
        mu0, var0 = self.bn.running_mean.view(shape), self.bn.running_var.view(shape)
        mu_w = x.mean(red, keepdim=True) if red else x; ex2_w = (x ** 2).mean(red, keepdim=True) if red else x ** 2
        c1, c2 = mu_w.cumsum(0), ex2_w.cumsum(0)
        if self.s1 is not None:
            c1, c2 = c1 + self.s1, c2 + self.s2
        n = self.n + torch.arange(1, len(x) + 1, device=x.device, dtype=x.dtype).view((-1,) + (1,) * (x.dim() - 1))
        mean = (self.n0 * mu0 + c1) / (self.n0 + n)
        var = ((self.n0 * (var0 + mu0 ** 2) + c2) / (self.n0 + n) - mean ** 2).clamp_min(1e-8)
        self.s1, self.s2, self.n = c1[-1:].detach(), c2[-1:].detach(), self.n + len(x)
        out = (x - mean) / torch.sqrt(var + self.bn.eps)
        if self.bn.affine:
            out = out * self.bn.weight.view(shape) + self.bn.bias.view(shape)
        return out


def with_causal_bn(model, n0):
    m = copy.deepcopy(model); wrappers = []
    def swap(mod):
        for name, child in mod.named_children():
            if isinstance(child, nn.modules.batchnorm._BatchNorm):
                w = CausalBN(child, n0); setattr(mod, name, w); wrappers.append(w)
            else:
                swap(child)
    swap(m); m.eval(); return m, wrappers


def predict_plain(model, x):
    model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(x), CHUNK):
            out.append(torch.softmax(model(torch.from_numpy(x[s:s + CHUNK]).to(dev)), 1).cpu().numpy())
    return np.concatenate(out)


def predict_adabn(model, x, stream, n0=N0):
    m, wrappers = with_causal_bn(model, n0); out = np.zeros((len(x), 3))
    with torch.no_grad():
        for s in np.unique(stream):
            idx = np.flatnonzero(stream == s)
            for w in wrappers: w.reset()
            for i in range(0, len(idx), CHUNK):                      # in acquisition order
                j = idx[i:i + CHUNK]
                out[j] = torch.softmax(m(torch.from_numpy(x[j]).to(dev)), 1).cpu().numpy()
    return out


def train(arch, seed, x, y, w):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = ZNet(arch).to(dev)
    xt = torch.from_numpy(x); yt = torch.from_numpy(y.astype(np.int64)); wt = torch.from_numpy(w.astype(np.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD); model.train()
    for _ in range(EPOCHS):
        perm = rng.permutation(len(x))
        for s in range(0, len(x), BATCH):
            b = torch.from_numpy(perm[s:s + BATCH])
            if len(b) < 2: continue
            loss = (nn.functional.cross_entropy(model(xt[b].to(dev)), yt[b].to(dev), reduction="none") * wt[b].to(dev)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def run_unit(name, d, raw, train_mask, held_mask, archs):
    parts = OUT / "parts"; parts.mkdir(parents=True, exist_ok=True)
    x_tr = np.ascontiguousarray(raw[train_mask]); x_h = np.ascontiguousarray(raw[held_mask])
    y_tr = d["y"][train_mask]; w_tr = group_weights(d["subject"][train_mask]); st_h = d["stream"][held_mask]
    for arch in archs:
        path = OUT / f"probs_{name}_{arch}.npz"
        if path.exists():
            print("skip", name, arch, flush=True); continue
        res = dict(y=d["y"][held_mask], stream=st_h); t0 = time.time()
        for i, off in enumerate(SEEDS):
            part = parts / f"{name}_{arch}{i}.pt"
            if part.exists():
                state = torch.load(part, map_location="cpu", weights_only=True)
            else:
                state = train(arch, ARCHS[arch][1] + off + sum(map(ord, name)) % 97, x_tr, y_tr, w_tr)
                tmp = part.with_suffix(".tmp"); torch.save(state, tmp); os.replace(tmp, part)
            model = ZNet(arch).to(dev); model.load_state_dict(state); model.eval()
            res[f"{arch}{i}"] = predict_plain(model, x_h)
            res[f"{arch}{i}_adabn30"] = predict_adabn(model, x_h, st_h)
            print(f"  {name} {arch}{i} {time.time() - t0:.0f}s", flush=True)
        tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)
    del x_tr, x_h


def score(archs):
    un = {u[1]: u for u in units()}; rows = []
    jobs = [("loso", f"S{h}", f"subject_{h}") for h in (0, 1, 2, 4, 5, 6, 7, 9)] + [("known", "known", "known")]
    for scope, uname, fname in jobs:
        us = [un[uname]] if scope == "loso" else [un[k] for k in KNOWN]
        for arch in archs:
            p = OUT / f"probs_{fname}_{arch}.npz"
            if not p.exists(): continue
            z = np.load(p); off = 0
            assert np.array_equal(z["y"], np.concatenate([u[2] for u in us])), f"{fname} {arch}: order mismatch"
            a30 = np.mean([z[f"{arch}{i}_adabn30"] for i in range(len(SEEDS))], 0)
            a0 = np.mean([z[f"{arch}{i}"] for i in range(len(SEEDS))], 0)
            for u in us:
                _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
                sc = lambda q: cell_mean(y, q.argmax(1), st, ctx)
                fuse = lambda nets: equalise(0.4 * br["covbal"] + 0.1 * br["ms"] + 0.5 * nets, st, 1.0, N0, False)
                ref_right = br["nets"].argmax(1) == y; new_right = a30[sl].argmax(1) == y
                for v, s in (("NB-087", sc(fuse(br["nets"]))), ("fusion member (primary)", sc(fuse((6 * br["nets"] + a30[sl]) / 7))),
                             ("nets only, ref", sc(br["nets"])), ("alone, AdaBN", sc(a30[sl])), ("alone, plain", sc(a0[sl])),
                             ("right where ref wrong", np.mean(new_right & ~ref_right)), ("wrong where ref right", np.mean(~new_right & ref_right))):
                    rows.append(dict(scope=scope, unit=unit, arch=arch, variant=v, score=s))
    r = pd.DataFrame(rows)
    if r.empty:
        print("nothing to score yet"); return
    tmp = OUT / "results_nb099.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb099.csv")
    for arch in archs:
        g = r[r.arch == arch]
        if g.empty: continue
        print(f"\n######## {arch} ({ARCHS[arch][0]})"); gate = {}
        for scope in ("loso", "known"):
            t = g[g.scope == scope].pivot(index="unit", columns="variant", values="score")
            if t.empty: continue
            dd = t["fusion member (primary)"] - t["NB-087"]; da = t["alone, AdaBN"] - t["nets only, ref"]
            print(f"  {scope} (n = {len(t)}): fusion member {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {(dd > 0).sum()}/{len(dd)};"
                  f" alone AdaBN {t['alone, AdaBN'].mean():.4f} vs ref nets {t['nets only, ref'].mean():.4f} ({da.mean():+.4f});"
                  f" plain {t['alone, plain'].mean():.4f}; right-where-ref-wrong {t['right where ref wrong'].mean():.3f},"
                  f" wrong-where-ref-right {t['wrong where ref right'].mean():.3f}")
            gate[scope] = (dd.mean(), int((dd > 0).sum()), len(dd))
        if len(gate) == 2:
            lo, kn = gate["loso"], gate["known"]
            a = lo[0] >= 0.02 and lo[1] >= 5 and kn[0] >= -0.01
            b = lo[0] >= -0.01 and kn[0] >= 0.02 and kn[1] >= 3
            print(f"  GATE: LOSO {lo[0]:+.4f} up {lo[1]}/{lo[2]}, known {kn[0]:+.4f} up {kn[1]}/{kn[2]}"
                  f" -> A {'pass' if a else 'fail'}, B {'pass' if b else 'fail'} -> {'PASS' if a or b else 'FAIL'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--archs", default=",".join(ARCHS), help="comma list, e.g. deep4,ifnet")
    ap.add_argument("--only", default=None, help="one unit: known or S<h>")
    a = ap.parse_args(); archs = [s for s in a.archs.split(",") if s]
    assert all(s in ARCHS for s in archs), archs
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.score_only:
        if a.only in (None, "known"):
            d, raw = load_all(COV_CACHE, RAW_ALL); held = np.isin(d["stream"], HELD_STREAMS)
            run_unit("known", d, raw, ~held, held, archs); del d, raw
        if a.only != "known":
            d, raw = load_joined(COV_CACHE, RAW_CACHE)
            for h in np.unique(d["subject"]):
                if a.only in (None, f"S{h}"):
                    run_unit(f"subject_{h}", d, raw, d["subject"] != h, d["subject"] == h, archs)
    score(archs)


if __name__ == "__main__":
    main()
