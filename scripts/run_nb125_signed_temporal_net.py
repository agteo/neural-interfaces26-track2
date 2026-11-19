"""NB-125: a small signed-waveform net as a second weak, diverse member beside ms (GPU).

Why: NB-123 showed the 0.1 ms slot is earned by DIFFERENT errors, not strength (ms alone 0.47-0.60 LOSO,
collapses on P04, yet beats a far stronger net in that slot).  Every other net computes band power
(square / log).  "TDNet" keeps the signed, time-locked waveform: no squaring, no log, no global pooling.
Different from NB-106 (a linear classifier on 0-8 Hz samples, 0.459 alone): a non-linear net on the
full band, used only as a small fusion member.

TDNet: per-window per-channel z-score -> average-pool 4 in time (30 Hz) -> spatial conv 41 -> 16 ->
temporal conv k 15 (16 -> 16) -> BatchNorm -> ELU -> average-pool 6 -> dropout 0.5 -> linear (flatten,
time kept).  Raw (unaligned) windows, as ms.  Training as NB-099/121: 45 epochs, AdamW lr 1e-3, wd 1e-2,
batch 64, subject-balanced; 2 seeds; causal AdaBN n0 30 at inference.

Pre-declared.  Reference NB-110 = equalise(0.4 delay3 + 0.1 ms + 0.5 nets).
  PRIMARY  equalise(0.4 delay3 + 0.1 (ms + td) / 2 + 0.5 nets); GATE A or B vs NB-110.
  Also: the same on the NB-116b stack vs NB-116b, spare-slot bar (LOSO >= 0; known >= +0.005, 3/4);
  td alone; error overlap with ms and with the nets.
GPU, about 1.5 GB RAM, about 6 min.  Resumable (checkpoint per net, npz per unit), atomic.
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
from run_nb099_architecture_screen import predict_adabn  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402
from run_nb112_urn_on_delay3 import units_d3  # noqa: E402
from run_nb115_delay_temperature import temper  # noqa: E402
import run_nb099_architecture_screen as nb099  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-125"
SEEDS, EPOCHS, LR, WD, BATCH = (0, 17), 45, 1e-3, 1e-2, 64
T116B = 1.4863104998135215
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); nb099.dev = dev


class TDNet(nn.Module):
    def __init__(self, n_chans=41, f=16):
        super().__init__()
        self.down = nn.AvgPool1d(4)
        self.spatial = nn.Conv1d(n_chans, f, 1, bias=False)
        self.temporal = nn.Conv1d(f, f, 15, padding=7, bias=False)
        self.bn = nn.BatchNorm1d(f)
        self.pool = nn.AvgPool1d(6)
        self.drop = nn.Dropout(0.5)
        self.head = nn.LazyLinear(3)

    def forward(self, x):
        x = x - x.mean(-1, keepdim=True); x = x / x.std(-1, keepdim=True).clamp_min(1e-6)
        x = self.pool(nn.functional.elu(self.bn(self.temporal(self.spatial(self.down(x))))))
        return self.head(self.drop(x.flatten(1)))


def make():
    m = TDNet().to(dev)
    with torch.no_grad():
        m(torch.zeros(2, 41, 480, device=dev))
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
    x_tr, x_h = np.ascontiguousarray(raw[train_mask]), np.ascontiguousarray(raw[held_mask])
    y_tr, w_tr, st_h = d["y"][train_mask], group_weights(d["subject"][train_mask]), d["stream"][held_mask]
    res = dict(y=d["y"][held_mask], stream=st_h)
    for i, off in enumerate(SEEDS):
        part = parts / f"{name}_td{i}.pt"
        if part.exists():
            state = torch.load(part, map_location="cpu", weights_only=True)
        else:
            state = train(12500 + off + sum(map(ord, name)) % 97, x_tr, y_tr, w_tr)
            tmp = part.with_suffix(".tmp"); torch.save(state, tmp); os.replace(tmp, part)
        m = make(); m.load_state_dict(state); m.eval(); res[f"td{i}"] = predict_adabn(m, x_h, st_h)
        print(f"  {name} td{i} {time.time() - t0:.0f}s", flush=True)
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
        td = (z["td0"][sl] + z["td1"][sl]) / 2; ms, nets = br["ms"], br["nets"]; mix = (ms + td) / 2
        sc = lambda q: cell_mean(y, q.argmax(1), st, ctx); eq = lambda c, m: equalise(0.4 * c + 0.1 * m + 0.5 * nets, st, 1.0, 30, False)
        urn = lambda q: apply(q, st, run, "sched", 1.0); d3t = temper(d3, T116B)
        tr, mr, nr = td.argmax(1) == y, ms.argmax(1) == y, nets.argmax(1) == y
        V = {"NB-110": sc(eq(d3, ms)), "NB-125 (primary)": sc(eq(d3, mix)), "NB-116b": sc(urn(eq(d3t, ms))),
             "NB-116b + td": sc(urn(eq(d3t, mix))), "td alone": sc(td), "ms alone": sc(ms),
             "td right where ms wrong": float(np.mean(tr & ~mr)), "td right where nets wrong": float(np.mean(tr & ~nr))}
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
        for a, b in (("NB-125 (primary)", "NB-110"), ("NB-116b + td", "NB-116b")):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:18s} vs {b:8s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)} down {int((dd < -1e-12).sum())}")
    if len(g.get("NB-125 (primary)", {})) == 2 and g["NB-125 (primary)"]["loso"][2] == 8:
        print(); print(gate_line("GATE [NB-125 vs NB-110]", g["NB-125 (primary)"]["loso"], g["NB-125 (primary)"]["known"]))
        lo, kn = g["NB-116b + td"]["loso"], g["NB-116b + td"]["known"]
        print(f"spare-slot bar [NB-116b + td vs NB-116b]: LOSO {lo[0]:+.4f}, known {kn[0]:+.4f} up {kn[1]}/4 -> "
              f"{'met' if lo[0] >= 0 and kn[0] >= 0.005 and kn[1] >= 3 else 'not met'}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--score-only", action="store_true"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.score_only:
        assert dev.type == "cuda", "NB-125 expects the GPU"
        d, raw = load_all(COV_CACHE, RAW_ALL); held = np.isin(d["stream"], HELD_STREAMS)
        run_unit("known", d, raw, ~held, held); del d, raw
        d, raw = load_joined(COV_CACHE, RAW_CACHE)
        for h in (0, 1, 2, 4, 5, 6, 7, 9):
            run_unit(f"subject_{h}", d, raw, d["subject"] != h, d["subject"] == h)
    score()


if __name__ == "__main__":
    main()
