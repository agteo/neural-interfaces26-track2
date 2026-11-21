"""NB-154: REVE fine-tuning recipe sweep (the Fable 2026-11-21 review's top hypothesis).

NB-107 (LP-FT, full encoder, 84k-dim flatten head, 10 FT epochs) memorised the training set (loss 1e-4) and
scored 0.491 alone on the screen units; NB-108 (aligned input, causal-BN head, 3 FT epochs) 0.526; the FROZEN
channel probe 0.548.  Fine-tuning made REVE worse than not fine-tuning, which points at over-fitting /
forgetting with ~2k training windows, not at the model.  Every recipe here attacks that:

  common  small head: mean over patches -> (41, 512) -> LayerNorm -> shared Linear(512, 32) + GELU per channel
          -> flatten 1,312 -> dropout 0.5 -> Linear(3)  (instead of the 84k-dim flatten)
          augmentation (train only): random circular time shift +-30 samples (0.25 s), Gaussian noise 0.1 SD
          before the z-score, channel dropout p 0.1 after it
          inner validation: one training subject (never P04 / P10) is held out; the weights of the epoch with
          the best validation balanced accuracy are kept (early stopping without touching the scored units)
  R0 frozen   encoder frozen, head only, 15 epochs, lr 1e-3                       (small-head probe baseline)
  R1 lora     LoRA rank 8 (alpha 16) on to_qkv / to_out of all 22 blocks, 12 epochs, lr 1e-3 (LoRA + head)
  R2 top4     top 4 blocks + final norm unfrozen, lr 3e-5 (head 1e-3), 10 epochs
  R3 llrd     full fine-tune, layer-wise lr decay 0.8 from 5e-5 at the top, head 1e-3, 8 epochs
  R4 lora_cbn R1 + NB-108's session elements: causal per-session Euclidean alignment of the input, BatchNorm
              head trained on single-session batches, causal BN per stream at inference (n0 30)
  all: AdamW wd 0.05, cosine decay after a 1-epoch warm-up, bf16, grad clip 1.0, subject-balanced CE, batch 32.

Reference and fusion exactly as NB-107 / NB-108 (chronological streams):
  NB-103 = equalise(0.4 delay + 0.1 ms + 0.5 nets);  member = equalise(0.35 delay + 0.1 ms + 0.35 nets + 0.2 REVE)

Pre-declared:
  STAGE 1 (S1, S4, known = 6 units, 1 seed, every recipe): a recipe ADVANCES only if alone mean >= 0.58 AND
      member vs NB-103 paired mean >= 0 over the 6 units (NB-108's bar).  If none advances, NB-154 FAILS and
      the REVE route stays closed.
  STAGE 2 (--stage 2 --recipe R: all 12 units, seeds 0 and 1 averaged; at most the best 2 advancing recipes):
      gate vs NB-103 on the member (A or B, gate_line).
  A stage-2 pass is a candidate for a NB-148-configuration rescore on shuffled streams and a packaging /
  timing check (separate scripts); nothing here builds a package.
GPU (4-6 GB at batch 32), CPU RAM about 3 GB.  Resumable: one npz per (stage, recipe, unit), atomic.
"""
import argparse, math, os, sys, time, warnings
os.environ.setdefault("HF_HUB_OFFLINE", "1")
if not os.environ.get("CUDA_VISIBLE_DEVICES"):          # helper modules hide the GPU on import otherwise
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb107_reve_screen import (DELAY, JOBS, KNOWN, amp, cell_mean, channel_names, equalise, gate_line,  # noqa: E402
                                   group_weights, load_raw, meta, paired, prep, reve, units)
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402
from run_nb099_architecture_screen import with_causal_bn  # noqa: E402
from run_nb108_reve_session_adaptive import causal_check, session_batches  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-154"
N0, BATCH, WD = 30, 32, 0.05
SCREEN = ("S1", "S4", "known")
REF, W = "NB-103", (0.35, 0.1, 0.35, 0.2)
HELD_STREAMS = (4, 5, 12, 13)
RECIPES = {
    "R0_frozen":   dict(mode="frozen", epochs=15, lr=1e-3),
    "R1_lora":     dict(mode="lora", epochs=12, lr=1e-3, rank=8, alpha=16),
    "R2_top4":     dict(mode="top", epochs=10, lr=3e-5, top=4),
    "R3_llrd":     dict(mode="llrd", epochs=8, lr=5e-5, decay=0.8),
    "R4_lora_cbn": dict(mode="lora", epochs=12, lr=1e-3, rank=8, alpha=16, session=True),
}
LR_HEAD = 1e-3
SEEDS = {1: (0,), 2: (0, 1)}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.a = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x):
        return self.base(x) + (x @ self.a.t().to(x.dtype)) @ self.b.t().to(x.dtype) * self.scale


class SweepREVE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg, self.enc = cfg, reve(3)               # enc.final_layer is unused
        for p in self.enc.parameters(): p.requires_grad_(False)
        if cfg["mode"] == "lora":
            for blk in self.enc.transformer.layers:
                att = blk[0]
                att.to_qkv = LoRALinear(att.to_qkv, cfg["rank"], cfg["alpha"])
                att.to_out = LoRALinear(att.to_out, cfg["rank"], cfg["alpha"])
        elif cfg["mode"] == "top":
            for blk in list(self.enc.transformer.layers)[-cfg["top"]:]:
                for p in blk.parameters(): p.requires_grad_(True)
            for p in self.enc.ln.parameters(): p.requires_grad_(True)
        elif cfg["mode"] == "llrd":
            for n, p in self.enc.named_parameters():
                if not n.startswith("final_layer"): p.requires_grad_(True)
        e = self.enc.embed_dim
        self.chan = nn.Sequential(nn.LayerNorm(e), nn.Linear(e, 32), nn.GELU())
        d = 41 * 32
        self.bn = nn.BatchNorm1d(d) if cfg.get("session") else nn.Identity()
        self.drop, self.lin = nn.Dropout(0.5), nn.Linear(d, 3)

    def forward(self, x, aug=False):                   # x: (B, 41, 480) tensor on dev
        if aug:
            B, C, T = x.shape
            sh = torch.randint(-30, 31, (B, 1, 1), device=x.device)
            idx = (torch.arange(T, device=x.device).view(1, 1, T) - sh) % T
            x = torch.gather(x, 2, idx.expand(B, C, T))
            x = x + 0.1 * x.std(-1, keepdim=True) * torch.randn_like(x)
        z = prep(x)
        if aug:
            z = z * (torch.rand(z.shape[0], z.shape[1], 1, device=z.device) > 0.1)
        with amp():
            f = self.enc(z, return_features=True)["features"]
        f = self.chan(f.float().mean(2)).flatten(1)
        return self.lin(self.drop(self.bn(f)))

    def head_params(self):
        return list(self.chan.parameters()) + list(self.bn.parameters()) + list(self.lin.parameters())

    def param_groups(self):
        cfg, groups = self.cfg, [{"params": self.head_params(), "lr": LR_HEAD}]
        if cfg["mode"] == "lora":
            groups[0]["lr"] = cfg["lr"]
            groups.append({"params": [p for n, p in self.enc.named_parameters() if n.endswith((".a", ".b"))], "lr": cfg["lr"]})
        elif cfg["mode"] == "top":
            groups.append({"params": [p for p in self.enc.parameters() if p.requires_grad], "lr": cfg["lr"]})
        elif cfg["mode"] == "llrd":
            L = len(self.enc.transformer.layers)
            for i, blk in enumerate(self.enc.transformer.layers):
                groups.append({"params": list(blk.parameters()), "lr": cfg["lr"] * cfg["decay"] ** (L - 1 - i)})
            groups.append({"params": list(self.enc.ln.parameters()), "lr": cfg["lr"]})
            low = [p for n, p in self.enc.named_parameters()
                   if not n.startswith(("transformer.", "ln.", "final_layer")) and p.requires_grad]
            groups.append({"params": low, "lr": cfg["lr"] * cfg["decay"] ** L})
        return groups

    def trainable_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.state_dict().items()
                if not k.startswith("enc.") or self.cfg["mode"] in ("top", "llrd") or k.endswith((".a", ".b"))}


def balanced_acc(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


@torch.inference_mode()
def predict_plain(model, x):
    model.eval(); out = []
    for a in range(0, len(x), 64):
        out.append(torch.softmax(model(torch.from_numpy(x[a:a + 64]).to(dev)), 1).float().cpu().numpy())
    return np.concatenate(out).astype(np.float64)


@torch.inference_mode()
def predict_causal(model, x, stream):
    m, wrappers = with_causal_bn(model, float(N0)); out = np.zeros((len(x), 3))
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s)
        for wr in wrappers: wr.reset()
        for a in range(0, len(idx), 64):
            j = idx[a:a + 64]; out[j] = torch.softmax(m(torch.from_numpy(x[j]).to(dev)), 1).float().cpu().numpy()
    del m; return out


def train(cfg, x, y, w, stream, vx, vy, seed, log, smoke=False):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); model = SweepREVE(cfg).to(dev)
    xt, yt, wt = torch.from_numpy(x), torch.as_tensor(y, dtype=torch.long), torch.as_tensor(w, dtype=torch.float32)
    if cfg.get("session"):
        batches = lambda: session_batches(stream, rng)
    else:
        def batches():
            perm = rng.permutation(len(x)); return [b for b in (perm[s:s + BATCH] for s in range(0, len(x), BATCH)) if len(b) >= 2]
    nb = len(batches()); epochs = 1 if smoke else cfg["epochs"]; steps, warm = epochs * nb, nb
    opt = torch.optim.AdamW(model.param_groups(), weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: (k + 1) / warm if k < warm else 0.5 * (1 + math.cos(math.pi * min(k - warm, steps - warm) / max(1, steps - warm))))
    n_tr = sum(p.numel() for g in model.param_groups() for p in g["params"])
    log(f"    {cfg['mode']}: {n_tr / 1e6:.2f}M trainable, {nb} batches/epoch")
    best, best_state, curve = -1.0, None, []
    for e in range(epochs):
        model.train(); model.enc.eval() if cfg["mode"] in ("frozen", "lora") else None; tot = 0.0
        for k, b in enumerate(batches()):
            if smoke and k >= 3: break
            logit = model(xt[b].to(dev), aug=True)
            loss = (nn.functional.cross_entropy(logit.float(), yt[b].to(dev), reduction="none") * wt[b].to(dev)).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0); opt.step(); sched.step()
            tot += loss.item() * len(b)
        va = balanced_acc(vy, predict_plain(model, vx).argmax(1)); curve.append(va)
        log(f"    seed {seed} epoch {e + 1}/{epochs} loss {tot / len(x):.4f} val {va:.4f}")
        if va > best:
            best, best_state = va, model.trainable_state()
    model.load_state_dict(best_state, strict=False)
    return model.eval(), int(np.argmax(curve)) + 1, curve


def run_unit(stage, rname, scope, name, splits, subj, cache, un, smoke=False):
    cfg = RECIPES[rname]; path = OUT / f"stage{stage}" / rname / f"{name}.npz"
    if path.exists() and not smoke:
        print("skip", stage, rname, name, flush=True); return
    t0 = time.time(); keep = np.isin(cache["d"]["split"], splits)
    d = {n: cache["d"][n][keep] for n in ("y", "subject", "stream")}; m = meta(splits)
    for n in ("y", "subject", "stream"):
        assert np.array_equal(d[n], m[n]), f"{name}: {n} order differs from the NB-085 meta"
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], HELD_STREAMS)
    us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
    assert np.array_equal(np.concatenate([u[2] for u in us]), d["y"][held]), f"{name}: order mismatch with units()"
    x = cache["x"][keep]
    if cfg.get("session"):
        prior = window_cov(x[~held].astype(np.float64)).mean(0); causal_check(x, d["stream"], prior)
        x = causal_align(x, d["stream"], prior)
    x = np.ascontiguousarray(x, dtype=np.float32)
    protected = set(np.unique(d["subject"][np.isin(d["stream"], HELD_STREAMS)]))
    cands = sorted(s for s in np.unique(d["subject"][~held]) if s not in protected)
    log = lambda s: print(s, flush=True); ps, info = [], []
    for sd in SEEDS[stage]:
        vsub = cands[(sd + sum(map(ord, name))) % len(cands)]
        val = (~held) & (d["subject"] == vsub); tr = (~held) & ~val
        if smoke:
            tr = tr & (np.cumsum(tr) <= 200); val = val & (np.cumsum(val) <= 64)
        log(f"  {rname} {name} seed {sd}: train {tr.sum()}, val subject {vsub} ({val.sum()}), held {held.sum()}")
        model, be, curve = train(cfg, x[tr], d["y"][tr], group_weights(d["subject"][tr]), d["stream"][tr],
                                 x[val], d["y"][val], 1540 + 31 * sd + sum(map(ord, name)) % 97, log, smoke)
        xh = x[held] if not smoke else x[held][:64]; sh = d["stream"][held] if not smoke else d["stream"][held][:64]
        ps.append(predict_causal(model, xh, sh) if cfg.get("session") else predict_plain(model, xh))
        info.append((vsub, be, max(curve))); del model; torch.cuda.empty_cache()
    if smoke:
        print(f"SMOKE {rname} {name}: pred {ps[0].shape}, rows sum {ps[0].sum(1)[:3]}, best epoch {info[0][1]}, {time.time() - t0:.0f}s"); return
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, p=np.mean(ps, 0), y=d["y"][held], stream=d["stream"][held],
             val_subject=np.array([i[0] for i in info]), best_epoch=np.array([i[1] for i in info]), best_val=np.array([i[2] for i in info]))
    os.replace(tmp, path); print(f"done stage{stage} {rname} {name}: {time.time() - t0:.0f}s", flush=True)


def score(un, stage):
    rows = []
    for rname in RECIPES:
        for scope, name, *_ in JOBS:
            p = OUT / f"stage{stage}" / rname / f"{name}.npz"
            if not p.exists(): continue
            z, zd = np.load(p), np.load(DELAY / f"{name}.npz"); us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
            yy = np.concatenate([u[2] for u in us]); assert np.array_equal(z["y"], yy) and np.array_equal(zd["y"], yy)
            off = 0
            for u in us:
                _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
                ms, nets, d2, q = br["ms"], br["nets"], zd["p"][sl], z["p"][sl]
                fuse = lambda r: equalise(r, st, 1.0, N0, False); sc = lambda r: cell_mean(y, r.argmax(1), st, ctx)
                ref = fuse(0.4 * d2 + 0.1 * ms + 0.5 * nets)
                for v, s in ((REF, sc(ref)), ("member", sc(fuse(W[0] * d2 + W[1] * ms + W[2] * nets + W[3] * q))),
                             ("alone", sc(q)), ("nets alone", sc(nets))):
                    rows.append(dict(recipe=rname, scope=scope, unit=unit, variant=v, score=s))
                if stage == 2:                      # POST HOC: REVE weight wr, the NB-103 members scaled by (1 - wr)
                    for wr in (0.1, 0.3, 0.4):
                        mix = (1 - wr) * (0.4 * d2 + 0.1 * ms + 0.5 * nets) + wr * q
                        rows.append(dict(recipe=rname, scope=scope, unit=unit, variant=f"posthoc w{wr}", score=sc(fuse(mix))))
    r = pd.DataFrame(rows)
    if r.empty:
        print("nothing to score yet"); return
    tmp = OUT / f"results_stage{stage}.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / f"results_stage{stage}.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(f"\n######## stage {stage}")
    for rname in RECIPES:
        g = r[r.recipe == rname]
        if g.empty: continue
        t = g.pivot(index="unit", columns="variant", values="score")
        scr = t.loc[[u for u in t.index if u in ("S1", "S4") + KNOWN]]
        line = f"{rname:12s} units {len(t):2d}  alone {t['alone'].mean():.4f}  nets alone {t['nets alone'].mean():.4f}"
        if stage == 1 and len(scr) == 6:
            m, up, n, se = paired(scr, "member", REF); a = scr["alone"].mean()
            line += f"  | STAGE 1: alone {a:.4f} (>= 0.58), member vs NB-103 {m:+.4f} up {up}/{n} (>= 0) -> " \
                    f"{'ADVANCE' if a >= 0.58 and m >= 0 else 'stop'}"
        print(line)
        gate = {}
        for scope in ("loso", "known"):
            ts = g[g.scope == scope].pivot(index="unit", columns="variant", values="score")
            if len(ts) < (8 if scope == "loso" else 4): continue
            m, up, n, se = paired(ts, "member", REF); gate[scope] = (m, up, n)
            print(f"    {scope}: member vs NB-103 {m:+.4f} (SE {se:.4f}) up {up}/{n}; alone {ts['alone'].mean():.4f}")
        if len(gate) == 2:
            print("    " + gate_line(f"GATE [{rname} member]", gate["loso"], gate["known"]))
            for v in sorted(c for c in g.variant.unique() if c.startswith("posthoc")):
                pg = {}
                for scope in ("loso", "known"):
                    ts = g[g.scope == scope].pivot(index="unit", columns="variant", values="score")
                    pg[scope] = paired(ts, v, REF)[:3]
                print(f"    {v} (POST HOC): loso {pg['loso'][0]:+.4f} up {pg['loso'][1]}/8, known {pg['known'][0]:+.4f} up {pg['known'][1]}/4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=(1, 2), default=1)
    ap.add_argument("--recipe", default=None, help="one recipe (default: all for stage 1; required for stage 2)")
    ap.add_argument("--only", default=None, help="one unit: S<h> or known")
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch, nothing saved")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(); un = {u[1]: u for u in units()}
    if not a.score_only:
        assert dev.type == "cuda", "NB-154 needs the GPU, but torch sees none: stop"
        assert a.stage == 1 or a.recipe, "stage 2 needs --recipe"
        torch.set_num_threads(os.cpu_count() or 4)
        print("channels:", len(channel_names()), flush=True)
        d, x = load_raw(); del d["cov"]; cache = {"d": d, "x": x}
        print(f"windows {len(x)}, device {dev}, stage {a.stage}", flush=True)
        recs = [a.recipe] if a.recipe else list(RECIPES)
        names = [a.only] if a.only else (list(SCREEN) if a.stage == 1 else [j[1] for j in JOBS])
        for rname in recs:                                       # recipe-major: each recipe finishes its units first
            for scope, name, splits, subj in JOBS:
                if name in names:
                    run_unit(a.stage, rname, scope, name, splits, subj, cache, un, a.smoke)
            if not a.smoke: score(un, a.stage)
    if not a.smoke: score(un, a.stage)


if __name__ == "__main__":
    main()
