"""NB-108: REVE rescue - aligned input + session-adaptive head (causal AdaBN analogue), lighter fine-tune.

NB-107: fine-tuned REVE (stateless, unaligned) collapsed on P04's later sessions (alone 0.34 / 0.35)
and failed stage 1 (alone 0.491; member vs NB-103 -0.022, known -0.043).  Our nets survive session
drift mainly through causal AdaBN (NB-081 / NB-083: known +0.035 to +0.045), helped by causal
Euclidean alignment.  REVE has neither.  Design checked with Fable (2026-11-15).  POST HOC: chosen after
the NB-107 screen units were seen, so even a pass is weak evidence and must be confirmed with fresh seeds.

Model per window:
  causal per-session Euclidean alignment (run_nb070 causal_align: running same-session shrunk covariance,
  prior = mean training-window covariance, weight 30) -> REVE input recipe of NB-107 (linear interpolation
  to 200 Hz, per-window per-channel z-score, clamp 15) -> REVE encoder -> mean over patches, (41 x 512)
  flattened -> BatchNorm1d(20,992) -> dropout 0.5 -> Linear(3).
  Training uses single-session batches (32 windows from one stream), so the BatchNorm normalises each batch
  with its own session's statistics.  At inference the BatchNorm is causal per stream (run_nb099
  CausalBN: prior = training running statistics with weight 30, then every window seen so far).
Schedule (lighter than NB-107): 5 epochs on BN + head with the encoder frozen (lr 1e-3), then 3 epochs on
everything (encoder lr 1e-5, head lr 3e-4, cosine), AdamW wd 0.05, bf16, grad clip 1.0, subject-balanced
cross-entropy.  2 seeds averaged.  Also saved for diagnosis: the same models with plain (frozen) BN.
Reference: NB-103 (submitted, sealed 0.752).

Pre-declared:
  member fusion: equalise(0.35 delay + 0.1 ms + 0.35 nets + 0.2 reve), gamma 1, n0 30  (as NB-107)
  STAGE 1 (S1, S4, known = 6 units): continue only if ALL hold:
      alone mean >= 0.58;  member vs NB-103 paired mean >= 0;  known member vs NB-103 mean >= -0.01.
      Otherwise NB-108 FAILS and the REVE route is closed (no further variants).
  STAGE 2 (all units): gate vs NB-103 on the member (A or B, as before).
  CONFIRMATION (only after a stage-2 pass): two fresh seeds on all units (--confirm) must pass the gate
      too before any packaging decision.
GPU.  About 3 GB CPU RAM.  Resumable: one npz per (arm, unit), atomic.
"""
import argparse, math, os, sys, time, warnings
os.environ.setdefault("HF_HUB_OFFLINE", "1")
if not os.environ.get("CUDA_VISIBLE_DEVICES"):          # some helper modules hide the GPU on import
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

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-108"
N0, BATCH, MIN_BATCH = 30, 32, 8
LP_EPOCHS, FT_EPOCHS, LR_LP, LR_ENC, LR_HEAD, WD = 5, 3, 1e-3, 1e-5, 3e-4, 0.05
SEEDS, CONFIRM_SEEDS = (0, 1), (2, 3)
SCREEN = ("S1", "S4", "known")
REF, W = "NB-103", (0.35, 0.1, 0.35, 0.2)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SessionREVE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = reve(3)                     # its own final_layer is unused
        d = 41 * self.enc.embed_dim
        self.bn, self.drop, self.lin = nn.BatchNorm1d(d), nn.Dropout(0.5), nn.Linear(d, 3)

    def forward(self, x):                      # x: (B, 41, 480) aligned, tensor on dev
        with amp():
            f = self.enc(prep(x), return_features=True)["features"]
        f = f.float().mean(2).flatten(1)
        return self.lin(self.drop(self.bn(f)))

    def head_params(self):
        return list(self.bn.parameters()) + list(self.lin.parameters())

    def enc_params(self):
        return [p for n, p in self.enc.named_parameters() if not n.startswith("final_layer")]


def session_batches(stream, rng):
    """Shuffled batches, each from a single stream; a short tail joins the previous batch."""
    out = []
    for s in np.unique(stream):
        idx = rng.permutation(np.flatnonzero(stream == s))
        chunks = [idx[a:a + BATCH] for a in range(0, len(idx), BATCH)]
        if len(chunks) > 1 and len(chunks[-1]) < MIN_BATCH:
            chunks[-2] = np.concatenate([chunks[-2], chunks.pop()])
        out += [c for c in chunks if len(c) >= 2]
    return [out[i] for i in rng.permutation(len(out))]


def train(x, y, w, stream, seed, log):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); model = SessionREVE().to(dev)
    xt = torch.from_numpy(x); yt = torch.as_tensor(y, dtype=torch.long); wt = torch.as_tensor(w, dtype=torch.float32)
    n_batches = len(session_batches(stream, np.random.default_rng(0)))

    def epoch(opt, sched, enc_train):
        model.train(); model.enc.train(enc_train); tot = 0.0
        for b in session_batches(stream, rng):
            logit = model(xt[b].to(dev))
            loss = (nn.functional.cross_entropy(logit, yt[b].to(dev), reduction="none") * wt[b].to(dev)).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if sched is not None: sched.step()
            tot += loss.item() * len(b)
        return tot / len(x)

    for p in model.enc.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(model.head_params(), lr=LR_LP, weight_decay=WD)
    for e in range(LP_EPOCHS):
        log(f"    seed {seed} LP epoch {e + 1}/{LP_EPOCHS} loss {epoch(opt, None, False):.4f}")
    for p in model.enc_params(): p.requires_grad_(True)
    opt = torch.optim.AdamW([{"params": model.enc_params(), "lr": LR_ENC}, {"params": model.head_params(), "lr": LR_HEAD}], weight_decay=WD)
    steps = FT_EPOCHS * n_batches
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + math.cos(math.pi * min(k, steps) / steps)))
    for e in range(FT_EPOCHS):
        log(f"    seed {seed} FT epoch {e + 1}/{FT_EPOCHS} loss {epoch(opt, sched, True):.4f}")
    return model.eval()


@torch.inference_mode()
def predict(model, x, stream):
    """Causal session BN (reset per stream, acquisition order) and plain BN, both (N, 3)."""
    m, wrappers = with_causal_bn(model, float(N0)); ad, pl = np.zeros((len(x), 3)), np.zeros((len(x), 3))
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s)
        for wr in wrappers: wr.reset()
        for a in range(0, len(idx), 64):
            j = idx[a:a + 64]; xb = torch.from_numpy(x[j]).to(dev)
            ad[j] = torch.softmax(m(xb), 1).float().cpu().numpy()
            pl[j] = torch.softmax(model(xb), 1).float().cpu().numpy()
    del m; return ad, pl


def causal_check(x, stream, prior):
    """Alignment of earlier windows must not depend on later ones."""
    i = np.flatnonzero(stream == stream[0])[:6]; a = causal_align(x[i], stream[i], prior)
    x2 = x[i].copy(); x2[-1] *= 1.5
    assert np.allclose(a[:-1], causal_align(x2, stream[i], prior)[:-1]), "alignment is not causal"


def run_unit(scope, name, splits, subj, cache, un, seeds, arm):
    path = OUT / arm / f"{name}.npz"
    if path.exists():
        print("skip", arm, name, flush=True); return
    t0 = time.time(); keep = np.isin(cache["d"]["split"], splits)
    d = {n: cache["d"][n][keep] for n in ("y", "subject", "stream")}; m = meta(splits)
    for n in ("y", "subject", "stream"):
        assert np.array_equal(d[n], m[n]), f"{name}: {n} order differs from the NB-085 meta"
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13)); train_m = ~held
    us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
    assert np.array_equal(np.concatenate([u[2] for u in us]), d["y"][held]), f"{name}: order mismatch with units()"
    x = cache["x"][keep]; prior = window_cov(x[train_m].astype(np.float64)).mean(0)
    causal_check(x, d["stream"], prior)
    xa = causal_align(x, d["stream"], prior)                      # causal per stream, train and held alike
    log = lambda s: print(s, flush=True); ads, pls = [], []
    for sd in seeds:
        model = train(np.ascontiguousarray(xa[train_m]), d["y"][train_m], group_weights(d["subject"][train_m]),
                      d["stream"][train_m], 1080 + 31 * sd + sum(map(ord, name)) % 97, log)
        ad, pl = predict(model, np.ascontiguousarray(xa[held]), d["stream"][held]); ads.append(ad); pls.append(pl)
        del model; torch.cuda.empty_cache()
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, p=np.mean(ads, 0), p_plain=np.mean(pls, 0), y=d["y"][held], stream=d["stream"][held]); os.replace(tmp, path)
    print(f"done {arm} {name}: {time.time() - t0:.0f}s", flush=True)


def score(un, arm):
    rows = []
    for scope, name, *_ in JOBS:
        p = OUT / arm / f"{name}.npz"
        if not p.exists(): continue
        z, zd = np.load(p), np.load(DELAY / f"{name}.npz"); us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
        yy = np.concatenate([u[2] for u in us]); assert np.array_equal(z["y"], yy) and np.array_equal(zd["y"], yy)
        off = 0
        for u in us:
            _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
            ms, nets, d2, q, qp = br["ms"], br["nets"], zd["p"][sl], z["p"][sl], z["p_plain"][sl]
            fuse = lambda r: equalise(r, st, 1.0, N0, False); sc = lambda r: cell_mean(y, r.argmax(1), st, ctx)
            ref = fuse(0.4 * d2 + 0.1 * ms + 0.5 * nets); rr, nr = ref.argmax(1) == y, q.argmax(1) == y
            for v, s in ((REF, sc(ref)), ("member", sc(fuse(W[0] * d2 + W[1] * ms + W[2] * nets + W[3] * q))),
                         ("alone", sc(q)), ("alone, plain BN", sc(qp)), ("nets alone", sc(nets)), ("delay alone", sc(d2)),
                         ("right where NB-103 wrong", np.mean(nr & ~rr)), ("wrong where NB-103 right", np.mean(~nr & rr))):
                rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows)
    if r.empty:
        print("nothing to score yet"); return
    tmp = OUT / f"results_{arm}.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / f"results_{arm}.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    t = r.pivot(index="unit", columns="variant", values="score"); print(f"\n######## {arm} (units {len(t)})"); print(t.round(4).to_string())
    scr = t.loc[[u for u in t.index if u in ("S1", "S4") + KNOWN]]
    if arm == "main" and len(scr) == 6:
        alone, (m, up, n, se) = scr["alone"].mean(), paired(scr, "member", REF)
        kn = (scr.loc[list(KNOWN), "member"] - scr.loc[list(KNOWN), REF]).mean()
        ok = alone >= 0.58 and m >= 0 and kn >= -0.01
        print(f"STAGE 1 (S1, S4, known): alone {alone:.4f} (>= 0.58), member vs NB-103 {m:+.4f} up {up}/{n} (>= 0),"
              f" known member {kn:+.4f} (>= -0.01) -> {'CONTINUE to all folds' if ok else 'STOP: NB-108 FAILS, REVE route closed'}")
    gate = {}
    for scope in ("loso", "known"):
        ts = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if len(ts) < (8 if scope == "loso" else 4): continue
        m, up, n, se = paired(ts, "member", REF); gate[scope] = (m, up, n)
        print(f"  {scope}: member vs NB-103 {m:+.4f} (SE {se:.4f}) up {up}/{n}; alone {ts['alone'].mean():.4f}"
              f" (plain BN {ts['alone, plain BN'].mean():.4f}; delay {ts['delay alone'].mean():.4f}, nets {ts['nets alone'].mean():.4f})")
    if len(gate) == 2:
        print(gate_line(f"GATE [{arm} member]", gate["loso"], gate["known"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="one unit: S<h> or known")
    ap.add_argument("--confirm", action="store_true", help="fresh seeds 2, 3 (only after a stage-2 pass)")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(); un = {u[1]: u for u in units()}; arm = "confirm" if a.confirm else "main"
    if not a.score_only:
        assert dev.type == "cuda", "NB-108 needs the GPU, but torch sees none: stop"
        torch.set_num_threads(os.cpu_count() or 4)
        print("channels:", channel_names(), flush=True)
        d, x = load_raw(); del d["cov"]; cache = {"d": d, "x": x}
        print(f"windows {len(x)}, device {dev}, arm {arm}", flush=True)
        for scope, name, splits, subj in JOBS:
            if a.only is None or a.only == name:
                run_unit(scope, name, splits, subj, cache, un, CONFIRM_SEEDS if a.confirm else SEEDS, arm)
    for arm_ in ("main", "confirm"):
        if (OUT / arm_).exists(): score(un, arm_)


if __name__ == "__main__":
    main()
