"""NB-121: a delay-embedded ShallowNet as a seventh net family in the NB-104 fusion.

Why: the time-delay embedding [x(t); x(t + lag)] gave the covariance branch its largest gain since NB-087
(NB-102: +0.029 alone over covbal; NB-103/104 swaps).  The nets (half the fusion) never had it.  In a
ShallowNet the spatial filter after the shared temporal filter can then mix each channel with a delayed
copy of itself, i.e. learn per-channel phase offsets (a 2-tap FIR per channel), which is what the delay
covariance captures.  New information for the nets, not another seed of the same family (NB-094).

Net ("shD"): causal per-session Euclidean alignment (run_nb070 causal_align, prior = mean training-window
covariance, n0 30, as the aligned "a" families), per-window per-channel z-score, embedding
[x(t); x(t + 3)] (82 channels, 477 samples; lag 3 = a quarter period at 10 Hz), then the package's
ShallowNet (20 filters, kernel 25, BatchNorm, square, mean-pool 60 / 15, log, dropout 0.5, linear).
Training as NB-099: 45 epochs, AdamW lr 1e-3, wd 1e-2, batch 64, subject-balanced loss; 2 seeds.
Inference: causal AdaBN n0 30 (NB-099 with_causal_bn), seed mean.

Pre-declared.  Reference: NB-110 = equalise(0.4 delay3 + 0.1 ms + 0.5 nets), nets = 6-family mean.
  PRIMARY   nets' = (6 * nets + shD) / 7, then the same fusion and equalisation.
  GATE      A or B vs NB-110.
  Also: the same change on the NB-116b stack vs NB-116b, with the spare-slot bar (LOSO >= 0; known >=
  +0.005, >= 3/4 up); shD alone vs the 6-family mean; error overlap.
GPU, about 1.5 GB RAM.  About 15-30 min for 9 units x 2 seeds.  Resumable: one checkpoint per net and one
npz per unit in outputs/NB-121, atomic.
"""
import os
if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # imported helpers may hide the GPU (NB-107 gotcha)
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
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402
from run_nb079_known_participant_specialists import HELD_STREAMS, RAW_CACHE as RAW_ALL, load_all  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb099_architecture_screen import predict_adabn  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402
from run_nb112_urn_on_delay3 import units_d3  # noqa: E402
from run_nb115_delay_temperature import temper  # noqa: E402
import run_nb099_architecture_screen as nb099  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-121"
LAG, SEEDS, EPOCHS, LR, WD, BATCH = 3, (0, 17), 45, 1e-3, 1e-2, 64
T116B = 1.4863104998135215
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); nb099.dev = dev
REF, PRIMARY, B116, B116D = "NB-110", "NB-110 + shD (primary)", "NB-116b", "NB-116b + shD"


class DelayShallow(nn.Module):
    def __init__(self, n_chans=41, filters=20, kernel=25):
        super().__init__()
        self.temporal = nn.Conv2d(1, filters, (1, kernel), padding=(0, kernel // 2), bias=False)
        self.spatial = nn.Conv2d(filters, filters, (2 * n_chans, 1), bias=False)
        self.bn = nn.BatchNorm2d(filters)
        self.pool = nn.AvgPool2d((1, 60), stride=(1, 15))
        self.drop = nn.Dropout(0.5)
        self.head = nn.LazyLinear(3)

    def forward(self, x):
        x = x - x.mean(-1, keepdim=True); x = x / x.std(-1, keepdim=True).clamp_min(1e-6)
        x = torch.cat([x[..., :-LAG], x[..., LAG:]], 1)               # [x(t); x(t + LAG)]
        x = self.bn(self.spatial(self.temporal(x[:, None])))
        return self.head(self.drop(torch.log(self.pool(x ** 2).clamp_min(1e-6)).flatten(1)))


def make():
    m = DelayShallow().to(dev)
    with torch.no_grad():
        m(torch.zeros(2, 41, 480, device=dev))                         # materialise the lazy head
    return m


def train(seed, x, y, w):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); model = make()
    xt, yt, wt = torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)), torch.from_numpy(w.astype(np.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD); model.train()
    for _ in range(EPOCHS):
        perm = rng.permutation(len(x))
        for s in range(0, len(x), BATCH):
            b = torch.from_numpy(perm[s:s + BATCH])
            if len(b) < 2: continue
            loss = (nn.functional.cross_entropy(model(xt[b].to(dev)), yt[b].to(dev), reduction="none") * wt[b].to(dev)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def run_unit(name, d, raw, train_mask, held_mask):
    path = OUT / f"probs_{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    t0 = time.time(); parts = OUT / "parts"; parts.mkdir(parents=True, exist_ok=True)
    prior = window_cov(raw[train_mask].astype(np.float64)).mean(0)
    xa = causal_align(raw, d["stream"], prior).astype(np.float32)          # causal per stream, train and held alike
    x_tr, x_h = np.ascontiguousarray(xa[train_mask]), np.ascontiguousarray(xa[held_mask]); del xa
    y_tr, w_tr, st_h = d["y"][train_mask], group_weights(d["subject"][train_mask]), d["stream"][held_mask]
    res = dict(y=d["y"][held_mask], stream=st_h)
    for i, off in enumerate(SEEDS):
        part = parts / f"{name}_shD{i}.pt"
        if part.exists():
            state = torch.load(part, map_location="cpu", weights_only=True)
        else:
            state = train(12100 + off + sum(map(ord, name)) % 97, x_tr, y_tr, w_tr)
            tmp = part.with_suffix(".tmp"); torch.save(state, tmp); os.replace(tmp, part)
        m = make(); m.load_state_dict(state); m.eval()
        res[f"shD{i}"] = predict_adabn(m, x_h, st_h)
        print(f"  {name} shD{i} {time.time() - t0:.0f}s", flush=True)
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path)


def score():
    rows = []; fname = lambda scope, unit: "known" if scope == "known" else f"subject_{unit[1:]}"
    cache = {}
    for scope, unit, y, st, ctx, run, br, d3 in units_d3():
        key = fname(scope, unit)
        if key not in cache:
            p = OUT / f"probs_{key}.npz"
            cache[key] = (np.load(p), [0]) if p.exists() else None
        if cache[key] is None: continue
        z, off = cache[key]; sl = slice(off[0], off[0] + len(y)); off[0] += len(y)
        assert np.array_equal(z["y"][sl], y), f"{unit}: order mismatch"
        shd = np.mean([z[f"shD{i}"][sl] for i in range(len(SEEDS))], 0); nets = br["nets"]; nets7 = (6 * nets + shd) / 7
        sc = lambda q: cell_mean(y, q.argmax(1), st, ctx); urn = lambda q: apply(q, st, run, "sched", 1.0)
        eq = lambda c, n: equalise(0.4 * c + 0.1 * br["ms"] + 0.5 * n, st, 1.0, 30, False)
        rr, nr = nets.argmax(1) == y, shd.argmax(1) == y
        V = {REF: sc(eq(d3, nets)), PRIMARY: sc(eq(d3, nets7)), B116: sc(urn(eq(temper(d3, T116B), nets))),
             B116D: sc(urn(eq(temper(d3, T116B), nets7))), "shD alone": sc(shd), "6-family nets alone": sc(nets),
             "shD right where nets wrong": float(np.mean(nr & ~rr)), "shD wrong where nets right": float(np.mean(~nr & rr))}
        for v, s in V.items():
            rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows)
    if r.empty:
        print("nothing to score yet"); return
    tmp = OUT / "results_nb121.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb121.csv")
    pd.set_option("display.width", 250); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if t.empty: continue
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string())
        for a, b in ((PRIMARY, REF), (B116D, B116), ("shD alone", "6-family nets alone")):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:24s} vs {b:20s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)} down {int((dd < -1e-12).sum())}")
    if len(g.get(PRIMARY, {})) == 2 and g[PRIMARY]["loso"][2] == 8:
        print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[PRIMARY]["loso"], g[PRIMARY]["known"]))
        lo, kn = g[B116D]["loso"], g[B116D]["known"]; ok = lo[0] >= 0 and kn[0] >= 0.005 and kn[1] >= 3
        print(f"spare-slot bar [{B116D} vs {B116}]: LOSO {lo[0]:+.4f}, known {kn[0]:+.4f} up {kn[1]}/4 -> {'met' if ok else 'not met'}")
    else:
        print("\nincomplete: not all units scored yet")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=None); ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    if not a.score_only:
        assert dev.type == "cuda", "NB-121 expects the GPU"
        print(f"device {dev}", flush=True)
        if a.only in (None, "known"):
            d, raw = load_all(COV_CACHE, RAW_ALL); held = np.isin(d["stream"], HELD_STREAMS)
            run_unit("known", d, raw, ~held, held); del d, raw
        if a.only != "known":
            d, raw = load_joined(COV_CACHE, RAW_CACHE)
            for h in (0, 1, 2, 4, 5, 6, 7, 9):
                if a.only in (None, f"S{h}"):
                    run_unit(f"subject_{h}", d, raw, d["subject"] != h, d["subject"] == h)
    score()


if __name__ == "__main__":
    main()
