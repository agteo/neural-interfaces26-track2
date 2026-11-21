"""NB-151: final-day spare-slot variants of NB-148, scored on shuffled streams (dev only).

Two inference-only changes to the NB-148 package (sealed 0.756), each scored against the NB-148 configuration in the
NB-142..144 seed-0 within-stream shuffle:
  1. delay3 re-centering prior n0 5 instead of 10 (nets and alignment stay 10).  Basis: NB-143, delay3 alone on
     shuffled streams n0 10 +0.013 / +0.023, n0 5 +0.016 / +0.036; the n0 30 -> 10 step transferred (+0.003 sealed).
     NB-144 only scored n0 5 jointly with nets n0 5 ('all-5'); d3 5 + nets 10 was never scored.
  2. A second, independently trained net set: the NB-093 session-BatchNorm nets (18 per unit: sh/shB/fb x raw/aligned
     x 3 seeds) averaged with the NB-083 nets (36 nets).  Basis: NB-094, +0.0029 / +0.0039 in the old chronological
     n0-30 NB-087 configuration; never scored in the NB-148 configuration.
Plus their combination.

Inputs (all on the GPU machine): NB-142 (shuffle order, d3 n0 30), NB-143 n0_5 / n0_10 (delay3 shuffled), NB-144
(NB-083 / NB-079 nets at n0 10 on the same shuffle), NB-093/parts (session-BN checkpoints), NB-085 units (ms).
GPU stage: NB-093 nets re-run inference-only at n0 10 (alignment + AdaBN), same shuffle as NB-144; one npz per unit,
atomic, resumable.  About 5 min on the RTX 4060 Ti (18 nets x 1 prior x 9 units), about 2 GB RAM.
Scoring stage: CPU, seconds (--score-only).

Fusion as NB-144: equalise(0.4 d3 + 0.1 ms + 0.5 nets, gamma 1, n0 30); ms stays chronological.
  REF     = NB-148 : d3 n0 10 + NB-083 nets n0 10
  V1      = d3 5   : d3 n0 5  + NB-083 nets n0 10
  V2      = 36 nets: d3 n0 10 + mean(NB-083, NB-093) nets n0 10
  V3      = d3 5 + 36 nets
Spare-slot bar (pre-declared; slots are free and only the best sealed score counts, so the bar is 'not expected to
be worse', not a significance gate): mean LOSO >= REF - 0.002 AND mean known >= REF - 0.002 AND LOSO + known >= +0.006.
Sealed transfer has been about 1/6 of dev (NB-116), so a passing variant is a +0.001..0.005 lottery ticket.
Usage: run_nb151_final_day_variants.py [--score-only]
"""
import argparse, os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = "0"          # run_nb095 / run_nb101 imports would otherwise hide the GPU
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_nb070_causal_aligned_bandpower_cv as al  # noqa: E402
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS  # noqa: E402
from run_nb079_known_participant_specialists import HELD_STREAMS, RAW_CACHE as RAW_ALL, load_all  # noqa: E402
from run_nb083_adabn_full_hybrid import FAMILIES, adabn_predict, dev  # noqa: E402
from run_nb085_cell_diagnostic import FAMS, units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-151"
NB142, NB143, NB144, PARTS93 = O / "NB-142", O / "NB-143", O / "NB-144", O / "NB-093/parts"
N0 = 10
REF, V1, V2, V3 = "NB-148 (ref)", "d3 n0 5", "36 nets", "d3 n0 5 + 36 nets"
BAR = 0.006


def run_unit(name, d, raw, held, part_tag):
    """NB-093 session-BN nets, inference only, n0 10, in the NB-142 shuffled order (as run_nb144.run_unit)."""
    f = OUT / f"{name}.npz"
    if f.exists():
        print("skip", name, flush=True); return
    t0 = time.time(); z142 = np.load(NB142 / f"{name}.npz"); pos, y142 = z142["pos"], z142["y"]
    hi = np.flatnonzero(held)[pos]
    assert np.array_equal(d["y"][hi], y142), f"{name}: shuffled order differs from NB-142"
    st = d["stream"][hi]; prior = al.window_cov(raw.astype(np.float64))[~held].mean(0)
    al.N0 = N0; xa = al.causal_align(raw[hi], st, prior); al.N0 = 30
    res = {}
    for fam, (cls, _wd, _base) in FAMILIES.items():
        for suffix, x in (("", raw[hi]), ("a", xa)):
            ps = []
            for i in range(len(SEED_OFFSETS)):
                part = PARTS93 / f"{part_tag}_{fam}{suffix}{i}.pt"
                assert part.exists(), f"missing NB-093 checkpoint {part}"
                state = torch.load(part, map_location="cpu", weights_only=True)
                model = cls(x.shape[1]).to(dev); model(torch.from_numpy(x[:2]).to(dev)); model.load_state_dict(state); model.eval()
                ps.append(adabn_predict(model, x, st, float(N0)))
            res[f"{fam}{suffix}_n{N0}"] = np.mean(ps, 0)
    OUT.mkdir(parents=True, exist_ok=True); tmp = OUT / f"{name}.tmp.npz"
    np.savez(tmp, y=d["y"][hi], **res); os.replace(tmp, f); print(f"done {name}: {time.time() - t0:.0f}s", flush=True)


def infer():
    if not (OUT / "known.npz").exists():
        d, raw = load_all(COV_CACHE, RAW_ALL); run_unit("known", d, raw, np.isin(d["stream"], HELD_STREAMS), "known"); del d, raw
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    for scope, name, splits, subj in JOBS:
        if scope == "loso":
            run_unit(name, d, raw, d["subject"] == subj, f"subject_{subj}")
    del d, raw


def score():
    un = {u[1]: u for u in units()}; rows = []
    for scope, name, *_ in JOBS:
        z93, z83, z142 = np.load(OUT / f"{name}.npz"), np.load(NB144 / f"{name}.npz"), np.load(NB142 / f"{name}.npz")
        z10, z5 = np.load(NB143 / "n0_10" / f"{name}.npz"), np.load(NB143 / "n0_5" / f"{name}.npz")
        pos = z142["pos"]
        assert np.array_equal(z93["y"], z83["y"]) and np.array_equal(z10["pos"], pos) and np.array_equal(z5["pos"], pos)
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
        cat = lambda f: np.concatenate([f(u) for u in us])
        ST, CTX, MS = cat(lambda u: u[3])[pos], cat(lambda u: u[4])[pos], cat(lambda u: u[6]["ms"])[pos]
        N83 = np.mean([z83[f"{fam}_n{N0}"] for fam in FAMS], 0)
        N93 = np.mean([z93[f"{fam}_n{N0}"] for fam in FAMS], 0)
        N36 = (N83 + N93) / 2
        for _, unit, *_r in us:
            j = np.flatnonzero(ST == _r[1][0]); y, st, ctx = z83["y"][j], ST[j], CTX[j]
            sc = lambda p: cell_mean(y, p.argmax(1), st, ctx)
            fu = lambda d3, nets: sc(equalise(0.4 * d3[j] + 0.1 * MS[j] + 0.5 * nets[j], st, 1.0, 30, False))
            V = {REF: fu(z10["p"], N83), V1: fu(z5["p"], N83), V2: fu(z10["p"], N36), V3: fu(z5["p"], N36),
                 "NB-093 nets only in fusion (18)": fu(z10["p"], N93),
                 "nets alone, NB-083": sc(N83[j]), "nets alone, NB-093": sc(N93[j]), "nets alone, 36": sc(N36[j])}
            rows += [dict(scope=scope, unit=unit, variant=k, score=s) for k, s in V.items()]
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.mean().round(4).to_string())
        for a in [c for c in t.columns if c != REF and "alone" not in c] + ["nets alone, NB-093", "nets alone, 36"]:
            b = REF if "alone" not in a else "nets alone, NB-083"; dd = t[a] - t[b]; up = int((dd > 1e-12).sum())
            g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:32s} vs {b:20s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
    print("\nSpare-slot bar: LOSO >= -0.002, known >= -0.002, LOSO + known >= +0.006 (vs NB-148 config)")
    for v in (V1, V2, V3):
        lo, kn = g[v]["loso"], g[v]["known"]
        ok = lo[0] >= -0.002 and kn[0] >= -0.002 and lo[0] + kn[0] >= BAR
        print(f"  {v:20s} LOSO {lo[0]:+.4f} ({lo[1]}/{lo[2]})  known {kn[0]:+.4f} ({kn[1]}/{kn[2]})  -> {'BUILD' if ok else 'skip'}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--score-only", action="store_true"); a = ap.parse_args()
    if not a.score_only:
        infer()
    score()


if __name__ == "__main__":
    main()
