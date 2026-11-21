"""NB-155: NB-154 R4 (REVE LoRA + causal alignment + causal session BN) - fresh-seed confirmation and NB-148-config rescore.

NB-154 post hoc stage 2 (seeds 0, 1): member vs NB-103 LOSO +0.0166 (6/8), known -0.0039 (2/4); gate A missed by 0.003.
Because that run was chosen after R4 missed its stage-1 bar, it must be confirmed before any further work:

  training   exactly NB-154 R4 (same code: run_nb154 train / RECIPES), FRESH seeds 2 and 3, averaged.
  CONFIRM    held windows in chronological order, alignment and causal BN n0 30 (as NB-154): member
             equalise(0.35 delay + 0.1 ms + 0.35 nets + 0.2 REVE) vs NB-103, gate A or B (gate_line).
  NB-148     held windows in the NB-142 seed-0 within-stream shuffle, alignment and causal BN n0 10 (NB-148's priors).
             REF = NB-148 config as NB-151: equalise(0.4 d3 n0 10 + 0.1 ms + 0.5 NB-083 nets n0 10, n0 30).
             member = equalise(0.8 * REF mix + 0.2 * REVE).  Post hoc weights 0.1 / 0.3 reported, not used to decide.
Pre-declared: proceed to a package only if BOTH
  (1) CONFIRM passes gate A or B, AND
  (2) NB-148 member vs REF: LOSO >= +0.005, known >= -0.005 (both means).
Otherwise R4 is closed.  GPU, ~35 min (9 units x 2 seeds), CPU RAM ~3 GB.  Resumable, one npz per unit, atomic.
"""
import argparse, os, sys, time, warnings
os.environ.setdefault("HF_HUB_OFFLINE", "1")
if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from pathlib import Path
import numpy as np, pandas as pd, torch

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_nb154_reve_ft_sweep as s154  # noqa: E402
import run_nb070_causal_aligned_bandpower_cv as al  # noqa: E402
from run_nb154_reve_ft_sweep import (DELAY, HELD_STREAMS, JOBS, KNOWN, RECIPES, cell_mean, equalise, gate_line,  # noqa: E402
                                     group_weights, load_raw, meta, paired, train, units, with_causal_bn, window_cov, dev)
from run_nb085_cell_diagnostic import FAMS  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-155"
NB142, NB143, NB144 = O / "NB-142", O / "NB-143", O / "NB-144"
SEEDS = (2, 3)
CFG = RECIPES["R4_lora_cbn"]


@torch.inference_mode()
def predict_cbn(model, x, stream, n0):
    m, wrappers = with_causal_bn(model, float(n0)); out = np.zeros((len(x), 3))
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s)
        for wr in wrappers: wr.reset()
        for a in range(0, len(idx), 64):
            j = idx[a:a + 64]; out[j] = torch.softmax(m(torch.from_numpy(x[j]).to(dev)), 1).float().cpu().numpy()
    del m; return out


def align(x, stream, prior, n0):
    old = al.N0; al.N0 = n0
    try:
        return np.ascontiguousarray(al.causal_align(x, stream, prior), dtype=np.float32)
    finally:
        al.N0 = old


def run_unit(scope, name, splits, subj, cache, un):
    path = OUT / f"{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    t0 = time.time(); keep = np.isin(cache["d"]["split"], splits)
    d = {n: cache["d"][n][keep] for n in ("y", "subject", "stream")}; m = meta(splits)
    for n in ("y", "subject", "stream"):
        assert np.array_equal(d[n], m[n]), f"{name}: {n} order differs from the NB-085 meta"
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], HELD_STREAMS)
    us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
    assert np.array_equal(np.concatenate([u[2] for u in us]), d["y"][held]), f"{name}: order mismatch with units()"
    pos = np.load(NB142 / f"{name}.npz")["pos"]; y142 = np.load(NB142 / f"{name}.npz")["y"]
    assert np.array_equal(d["y"][held][pos], y142), f"{name}: NB-142 shuffle does not match the held order"
    x = cache["x"][keep]; prior = window_cov(x[~held].astype(np.float64)).mean(0)
    xa = align(x, d["stream"], prior, 30)                               # chronological, as NB-154 (training + CONFIRM)
    xh, sh = x[held], d["stream"][held]
    xs = align(xh[pos], sh[pos], prior, 10)                             # NB-148 order and prior
    protected = set(np.unique(d["subject"][np.isin(d["stream"], HELD_STREAMS)]))
    cands = sorted(s for s in np.unique(d["subject"][~held]) if s not in protected)
    log = lambda s: print(s, flush=True); pc, ps = [], []
    for sd in SEEDS:
        vsub = cands[(sd + sum(map(ord, name))) % len(cands)]
        val = (~held) & (d["subject"] == vsub); tr = (~held) & ~val
        log(f"  R4 {name} seed {sd}: train {tr.sum()}, val subject {vsub}, held {held.sum()}")
        model, be, curve = train(CFG, xa[tr], d["y"][tr], group_weights(d["subject"][tr]), d["stream"][tr],
                                 xa[val], d["y"][val], 1540 + 31 * sd + sum(map(ord, name)) % 97, log)
        pc.append(predict_cbn(model, np.ascontiguousarray(xa[held]), sh, 30))
        ps.append(predict_cbn(model, xs, sh[pos], 10)); del model; torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True); tmp = OUT / f"{name}.tmp.npz"
    np.savez(tmp, p_chrono=np.mean(pc, 0), p_shuf=np.mean(ps, 0), y=d["y"][held], pos=pos)
    os.replace(tmp, path); print(f"done {name}: {time.time() - t0:.0f}s", flush=True)


def score():
    un = {u[1]: u for u in units()}; rows = []
    for scope, name, *_ in JOBS:
        if not (OUT / f"{name}.npz").exists(): continue
        z = np.load(OUT / f"{name}.npz"); us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
        yy = np.concatenate([u[2] for u in us]); assert np.array_equal(z["y"], yy)
        # CONFIRM: chronological, vs NB-103 (as NB-154)
        zd = np.load(DELAY / f"{name}.npz"); off = 0
        for u in us:
            _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
            ms, nets, d2, q = br["ms"], br["nets"], zd["p"][sl], z["p_chrono"][sl]
            fu = lambda r: cell_mean(y, equalise(r, st, 1.0, 30, False).argmax(1), st, ctx)
            rows += [dict(part="confirm", scope=scope, unit=unit, variant="REF", score=fu(0.4 * d2 + 0.1 * ms + 0.5 * nets)),
                     dict(part="confirm", scope=scope, unit=unit, variant="member",
                          score=fu(0.35 * d2 + 0.1 * ms + 0.35 * nets + 0.2 * q)),
                     dict(part="confirm", scope=scope, unit=unit, variant="alone", score=cell_mean(y, q.argmax(1), st, ctx))]
        # NB-148 config: shuffled, as NB-151
        pos = z["pos"]; z83, z10 = np.load(NB144 / f"{name}.npz"), np.load(NB143 / "n0_10" / f"{name}.npz")
        assert np.array_equal(z10["pos"], pos) and np.array_equal(z83["y"], yy[pos])
        cat = lambda f: np.concatenate([f(u) for u in us])
        ST, CTX, MS = cat(lambda u: u[3])[pos], cat(lambda u: u[4])[pos], cat(lambda u: u[6]["ms"])[pos]
        N83 = np.mean([z83[f"{fam}_n10"] for fam in FAMS], 0); Q = z["p_shuf"]; Y = yy[pos]
        for _, unit, *_r in us:
            j = np.flatnonzero(ST == _r[1][0]); y, st, ctx = Y[j], ST[j], CTX[j]
            mix = 0.4 * z10["p"][j] + 0.1 * MS[j] + 0.5 * N83[j]
            fu = lambda r: cell_mean(y, equalise(r, st, 1.0, 30, False).argmax(1), st, ctx)
            rows.append(dict(part="nb148", scope=scope, unit=unit, variant="REF", score=fu(mix)))
            for w in (0.1, 0.2, 0.3):
                rows.append(dict(part="nb148", scope=scope, unit=unit, variant=f"member w{w}", score=fu((1 - w) * mix + w * Q[j])))
            rows.append(dict(part="nb148", scope=scope, unit=unit, variant="alone", score=cell_mean(y, Q[j].argmax(1), st, ctx)))
    r = pd.DataFrame(rows)
    if r.empty:
        print("nothing to score yet"); return
    tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    res = {}
    for part, var in (("confirm", "member"), ("nb148", "member w0.1"), ("nb148", "member w0.2"), ("nb148", "member w0.3")):
        for scope in ("loso", "known"):
            t = r[(r.part == part) & (r.scope == scope)].pivot(index="unit", columns="variant", values="score")
            if len(t) < (8 if scope == "loso" else 4): continue
            mm, up, n, se = paired(t, var, "REF"); res[(part, var, scope)] = (mm, up, n)
            print(f"{part:8s} {var:12s} {scope:5s} vs REF {mm:+.4f} (SE {se:.4f}) up {up}/{n};  alone {t['alone'].mean():.4f}, REF {t['REF'].mean():.4f}")
    if ("confirm", "member", "known") in res and ("confirm", "member", "loso") in res:
        gl = gate_line("CONFIRM GATE [R4 seeds 2,3 vs NB-103]", res[("confirm", "member", "loso")], res[("confirm", "member", "known")])
        print(gl); c1 = "PASS" in gl.split("->")[-1]
        lo, kn = res[("nb148", "member w0.2", "loso")][0], res[("nb148", "member w0.2", "known")][0]
        c2 = lo >= 0.005 and kn >= -0.005
        print(f"NB-148 bar (w0.2): LOSO {lo:+.4f} (>= +0.005), known {kn:+.4f} (>= -0.005) -> {'ok' if c2 else 'fail'}")
        print(f"DECISION: {'PROCEED to package' if c1 and c2 else 'STOP: R4 closed'}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=None); ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(); un = {u[1]: u for u in units()}
    if not a.score_only:
        assert dev.type == "cuda", "NB-155 needs the GPU"
        torch.set_num_threads(os.cpu_count() or 4)
        d, x = load_raw(); del d["cov"]; cache = {"d": d, "x": x}
        print(f"windows {len(x)}, device {dev}", flush=True)
        for scope, name, splits, subj in JOBS:
            if a.only is None or a.only == name:
                run_unit(scope, name, splits, subj, cache, un)
    score()


if __name__ == "__main__":
    main()
