"""NB-130: TSMNet-style SPD network as a fusion member (Fable review 2026-11-19, option C).

Why: no SPD network has been tried.  delay3 (fixed filter bank + covariance + per-session re-centering)
is the branch most robust on P04; the conv nets learn their filters but pool band power.  An SPD net learns
its temporal and spatial filters end to end AND keeps the covariance geometry with per-session
re-centering, so it may make errors different from both.

Net ("spd", after Kobler et al. 2022 TSMNet, written here from the description; no pretrained weights):
  input raw windows / one global scale (unaligned, as ms) ->
  temporal Conv2d(1, 8, (1, 25)) -> spatial Conv2d(8, 24, (41, 1)) -> covariance over time (24 x 24, + 1e-4 tr I)
  -> BiMap W^T C W (24 -> 16, + 1e-5 I) -> matrix log (float64 eigh) -> SESSION RE-CENTERING (subtract the
  session's mean log-matrix: log-Euclidean SPD batch norm) -> upper triangle (136) -> dropout 0.5 -> linear 3.
  Training: every batch comes from ONE training stream (domain-specific batches, as TSMNet); its re-centering
  uses that batch's mean.  45 epochs, AdamW lr 1e-3, wd 1e-2, batch 64, subject-balanced loss; 3 seeds.
  Inference (causal): per stream, mean_t = (30 * training-mean + sum_{i<=t} L_i) / (30 + t), the AdaBN rule.

Pre-declared.  Reference NB-116 = urn(equalise(0.4 d3 + 0.1 ms + 0.5 nets)).
  PRECONDITION (Fable): spd alone >= 0.58 LOSO mean and >= 0.55 P04 mean; otherwise FAIL whatever the fusion.
  PRIMARY  urn(equalise(0.4 d3 + 0.1 (ms + spd) / 2 + 0.5 nets)) vs NB-116; GATE A or B (and the precondition).
  Also (not promotable): spd as a 7th net family, nets' = (6 nets + spd) / 7; error overlap with d3 and nets.
GPU, about 1.5 GB RAM, about 30-40 min (9 units x 3 seeds).  Resumable (checkpoint per net, npz per unit), atomic.
"""
import os
if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE  # noqa: E402
from run_nb079_known_participant_specialists import HELD_STREAMS, RAW_CACHE as RAW_ALL, load_all  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402
from run_nb112_urn_on_delay3 import units_d3  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-130"
SEEDS, EPOCHS, LR, WD, BATCH, N0 = (0, 17, 31), 45, 1e-3, 1e-2, 64, 30.0
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IU = torch.triu_indices(16, 16)


def logm(S):
    e, V = torch.linalg.eigh(S)
    return (V * torch.log(e.clamp_min(1e-10))[..., None, :]) @ V.transpose(-1, -2)


class SPDNet(nn.Module):
    def __init__(self, n_chans=41, f=8, d=24, k=16):
        super().__init__()
        self.temporal = nn.Conv2d(1, f, (1, 25), padding=(0, 12), bias=False)
        self.spatial = nn.Conv2d(f, d, (n_chans, 1), bias=False)
        self.W = nn.Parameter(torch.linalg.qr(torch.randn(d, k))[0])
        self.drop = nn.Dropout(0.5)
        self.head = nn.Linear(k * (k + 1) // 2, 3)
        self.register_buffer("mean_log", torch.zeros(k, k, dtype=torch.float64))

    def logcov(self, x):
        z = self.spatial(self.temporal(x[:, None])).squeeze(2)                  # (B, d, T)
        z = (z - z.mean(-1, keepdim=True)).double()
        C = z @ z.transpose(-1, -2) / z.shape[-1]
        C = C + 1e-4 * C.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None] * torch.eye(C.shape[-1], device=C.device, dtype=C.dtype)
        W = self.W.double(); S = W.T @ C @ W
        S = S + 1e-5 * torch.eye(S.shape[-1], device=S.device, dtype=S.dtype)
        return logm(S)

    def classify(self, L):
        return self.head(self.drop(L[:, IU[0], IU[1]].float()))

    def forward(self, x):                                                       # training: one stream per batch
        L = self.logcov(x); return self.classify(L - L.mean(0, keepdim=True))


def train(seed, x, y, w, stream):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); model = SPDNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD); model.train()
    groups = [np.flatnonzero(stream == s) for s in np.unique(stream)]
    xt, yt, wt = torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)), torch.from_numpy(w.astype(np.float32))
    for _ in range(EPOCHS):
        batches = []
        for g in groups:
            p = rng.permutation(g); batches += [p[i:i + BATCH] for i in range(0, len(p), BATCH) if len(p[i:i + BATCH]) >= 8]
        for j in rng.permutation(len(batches)):
            b = torch.from_numpy(batches[j])
            loss = (nn.functional.cross_entropy(model(xt[b].to(dev)), yt[b].to(dev), reduction="none") * wt[b].to(dev)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():                                                       # training mean log-matrix = the causal prior
        model.mean_log.copy_(torch.cat([model.logcov(xt[i:i + 256].to(dev)) for i in range(0, len(x), 256)]).mean(0))
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def predict_causal(model, x, stream):
    out = np.zeros((len(x), 3))
    with torch.no_grad():
        for s in np.unique(stream):
            idx = np.flatnonzero(stream == s)                                   # chronological within the stream
            L = torch.cat([model.logcov(torch.from_numpy(x[idx[i:i + 128]]).to(dev)) for i in range(0, len(idx), 128)])
            t = torch.arange(1, len(L) + 1, device=L.device, dtype=L.dtype)[:, None, None]
            mean = (N0 * model.mean_log + torch.cumsum(L, 0)) / (N0 + t)        # uses windows <= t only
            out[idx] = torch.softmax(model.classify(L - mean), 1).cpu().numpy()
    return out


def run_unit(name, d, raw, scale, train_mask, held_mask):
    path = OUT / f"probs_{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    t0 = time.time(); parts = OUT / "parts"; parts.mkdir(parents=True, exist_ok=True)
    x_tr, x_h = np.ascontiguousarray(raw[train_mask] / scale), np.ascontiguousarray(raw[held_mask] / scale)
    y_tr, w_tr, st_tr, st_h = d["y"][train_mask], group_weights(d["subject"][train_mask]), d["stream"][train_mask], d["stream"][held_mask]
    res = dict(y=d["y"][held_mask], stream=st_h)
    for i, off in enumerate(SEEDS):
        part = parts / f"{name}_spd{i}.pt"
        if part.exists():
            state = torch.load(part, map_location="cpu", weights_only=True)
        else:
            state = train(13000 + off + sum(map(ord, name)) % 97, x_tr, y_tr, w_tr, st_tr)
            tmp = part.with_suffix(".tmp"); torch.save(state, tmp); os.replace(tmp, part)
        m = SPDNet().to(dev); m.load_state_dict(state); m.eval(); res[f"spd{i}"] = predict_causal(m, x_h, st_h)
        print(f"  {name} spd{i} {time.time() - t0:.0f}s", flush=True)
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)


def score():
    rows = []; cache = {}
    for scope, unit, y, st, ctx, run, br, d3 in units_d3():
        key = "known" if scope == "known" else f"subject_{unit[1:]}"
        if key not in cache:
            p = OUT / f"probs_{key}.npz"; cache[key] = [np.load(p), 0] if p.exists() else None
        if cache[key] is None: continue
        z, off = cache[key]; sl = slice(off, off + len(y)); cache[key][1] += len(y)
        assert np.array_equal(z["y"][sl], y)
        spd = np.mean([z[f"spd{i}"][sl] for i in range(len(SEEDS))], 0); ms, nets = br["ms"], br["nets"]
        sc = lambda q: cell_mean(y, q.argmax(1), st, ctx); urn = lambda q: apply(q, st, run, "sched", 1.0)
        eq = lambda m, n: equalise(0.4 * d3 + 0.1 * m + 0.5 * n, st, 1.0, 30, False)
        sr = spd.argmax(1) == y
        V = {"NB-116": sc(urn(eq(ms, nets))), "NB-130 (primary)": sc(urn(eq((ms + spd) / 2, nets))),
             "7th family": sc(urn(eq(ms, (6 * nets + spd) / 7))), "spd alone": sc(spd), "d3 alone": sc(d3), "nets alone": sc(nets),
             "spd right where d3 wrong": float(np.mean(sr & (d3.argmax(1) != y))), "spd right where nets wrong": float(np.mean(sr & (nets.argmax(1) != y)))}
        for v, s in V.items():
            rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows)
    if r.empty:
        print("nothing to score yet"); return
    tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 250); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if t.empty: continue
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string())
        for a in ("NB-130 (primary)", "7th family"):
            dd = t[a] - t["NB-116"]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:17s} vs NB-116 {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)} down {int((dd < -1e-12).sum())}")
        g.setdefault("alone", {})[scope] = t["spd alone"]
    if len(g.get("NB-130 (primary)", {})) == 2 and g["NB-130 (primary)"]["loso"][2] == 8:
        lo, kn = g["alone"]["loso"].mean(), g["alone"]["known"][[u for u in g["alone"]["known"].index if u.startswith("P04")]].mean()
        pre = lo >= 0.58 and kn >= 0.55
        print(f"\nPRECONDITION spd alone: LOSO {lo:.4f} (>= 0.58), P04 {kn:.4f} (>= 0.55) -> {'met' if pre else 'NOT met'}")
        print(gate_line("GATE [NB-130 vs NB-116]", g["NB-130 (primary)"]["loso"], g["NB-130 (primary)"]["known"]) + ("" if pre else "  (precondition not met -> FAIL)"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--score-only", action="store_true"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.smoke:                                                                 # shape / gradient check on random data, nothing saved
        m = SPDNet().to(dev); x = torch.randn(16, 41, 480, device=dev); l = m(x).sum(); l.backward()
        print("smoke ok", m(x).shape, float(l)); return
    if not a.score_only:
        assert dev.type == "cuda", "NB-130 expects the GPU"
        d, raw = load_all(COV_CACHE, RAW_ALL); held = np.isin(d["stream"], HELD_STREAMS); scale = float(raw[~held].std())
        run_unit("known", d, raw, scale, ~held, held); del d, raw
        d, raw = load_joined(COV_CACHE, RAW_CACHE)
        for h in (0, 1, 2, 4, 5, 6, 7, 9):
            m = d["subject"] == h; scale = float(raw[~m].std())
            run_unit(f"subject_{h}", d, raw, scale, ~m, m)
    score()


if __name__ == "__main__":
    main()
