"""NB-146: training length and recipe for the Shallow nets (2026-11-20, user idea: "longer epochs or more training").

Basis: every net since NB-065 trains with AdamW, constant lr 1e-3, a fixed 45 epochs, batch 64, no schedule, no
label smoothing.  Training length / schedule was never swept (NB-075..077 tried dropout/mixup/SWA, NB-082
augmentation, NB-090/091 more windows).  The leader's test pass is 2.4x ours.

Families: sh (ShallowNet on raw) and sha (ShallowNet on causally aligned input), 3 seeds each, the NB-083 seeds,
NB-083 data / alignment / subject-balanced weights.  Units: 8 LOSO folds (load_joined) + known (load_all, P04/P10
later sessions held out).  Arms:
  A  constant lr 1e-3 (current recipe), one run to 150 epochs with snapshots at 20, 45, 90, 150
     (the 45 snapshot re-trains NB-083's checkpoint; reproduction check against the saved NB-083 probabilities).
  B  cosine-annealed lr 1e-3 -> 0 over 150 epochs + label smoothing 0.1 (pre-declared PRIMARY).
Inference: causal AdaBN n0 30 in stream order (run_nb083 adabn_predict), as the NB-083 / NB-110 nets.
Scoring: nets = mean of the six NB-083 families with sh / sha replaced by the new ones; fusion NB-110 =
equalise(0.4 d3 + 0.1 ms + 0.5 nets).  REF = NB-110 with the saved NB-083 nets.  GATE A or B (gate_line).
If B (or an A snapshot) passes, the other four families would be retrained with that recipe (stage 2).
GPU about 1.5-2 h (2 families x 2 arms x 3 seeds x 9 units, 150 epochs), RAM about 3 GB.  Resumable: one npz per
unit, atomic; checkpoints are not kept.  Run:  .venv\\Scripts\\python.exe scripts\\run_nb146_training_recipe.py
"""
import os, sys, time
os.environ["CUDA_VISIBLE_DEVICES"] = "0"          # run_nb095 / run_nb101 imports would otherwise hide the GPU
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS, ShallowNet  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402
from run_nb079_known_participant_specialists import HELD_STREAMS, RAW_CACHE as RAW_ALL, load_all, make  # noqa: E402
from run_nb083_adabn_full_hybrid import adabn_predict, dev  # noqa: E402
from run_nb085_cell_diagnostic import FAMS, m3, units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-146"; D3 = O / "NB-104/delay3"; P83 = O / "NB-083"
EPOCHS, SNAPS, LR, WD, BATCH, BASE = 150, (20, 45, 90, 150), 1e-3, 1e-2, 64, 6600   # sh family: ShallowNet, wd 1e-2, base 6600
REF, PRIMARY = "NB-110", "B cosine+LS 150 (primary)"


def train(seed, x, y, w, arm):
    """Arm A: constant lr, returns snapshots {epoch: state}; arm B: cosine + label smoothing, final state."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = make(ShallowNet, x, dev)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)), torch.from_numpy(w.astype(np.float32))),
                        batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(loader)) if arm == "B" else None
    ls = 0.1 if arm == "B" else 0.0; snaps = {}
    model.train()
    for ep in range(1, EPOCHS + 1):
        for xb, yb, wb in loader:
            loss = (nn.functional.cross_entropy(model(xb.to(dev)), yb.to(dev), reduction="none", label_smoothing=ls) * wb.to(dev)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if sched is not None:
                sched.step()
        if arm == "A" and ep in SNAPS:
            snaps[ep] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if arm == "B":
        snaps[EPOCHS] = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return snaps


def run_unit(name, d, raw, train_mask, held_mask):
    f = OUT / f"{name}.npz"
    if f.exists():
        print("skip", name, flush=True); return
    t0 = time.time()
    aligned = causal_align(raw, d["stream"], window_cov(raw.astype(np.float64))[train_mask].mean(0))
    w = group_weights(d["subject"][train_mask]); st = d["stream"][held_mask]; res = dict(y=d["y"][held_mask], stream=st)
    for suffix, x in (("", raw), ("a", aligned)):
        for i, off in enumerate(SEED_OFFSETS):
            seed = BASE + off + (0 if suffix else 50) + sum(map(ord, name)) % 97      # NB-083 seed rule
            for arm in ("A", "B"):
                for ep, state in train(seed, x[train_mask], d["y"][train_mask], w, arm).items():
                    model = make(ShallowNet, x, dev); model.load_state_dict(state); model.eval()
                    res[f"sh{suffix}{i}_{arm}{ep}"] = adabn_predict(model, x[held_mask], st, 30.0)
            print(f"  {name} sh{suffix}{i}: {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); tmp = OUT / f"{name}.tmp.npz"; np.savez(tmp, **res); os.replace(tmp, f)
    print(f"done {name}: {time.time() - t0:.0f}s", flush=True)


def main():
    if not (OUT / "known.npz").exists():
        d, raw = load_all(COV_CACHE, RAW_ALL); held = np.isin(d["stream"], HELD_STREAMS)
        run_unit("known", d, raw, ~held, held); del d, raw
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    for scope, name, splits, subj in JOBS:
        if scope == "loso":
            run_unit(f"subject_{subj}", d, raw, d["subject"] != subj, d["subject"] == subj)
    del d, raw
    un = {u[1]: u for u in units()}; rows = []
    arms = [f"A{e}" for e in SNAPS] + [f"B{EPOCHS}"]
    for scope, name, splits, subj in JOBS:
        tag = "known" if scope == "known" else f"subject_{subj}"
        z = np.load(OUT / f"{tag}.npz"); z83 = np.load(P83 / f"probs_{tag}.npz"); z3 = np.load(D3 / f"{name}.npz")["p"]
        assert np.array_equal(z["y"], z83["y"]); us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        old = {fam: m3(z83, fam, "_adabn30") for fam in FAMS}
        new = {a: {fam: np.mean([z[f"{fam}{i}_{a}"] for i in range(3)], 0) for fam in ("sh", "sha")} for a in arms}
        for _, unit, y, st, ctx, run, br in us:
            n = len(y); sl = slice(off, off + n); off += n
            m = np.isin(z["stream"], np.unique(st)); assert m.sum() == n
            sc = lambda p: cell_mean(y, p.argmax(1), st, ctx)
            nets_old = np.mean([old[f][m] for f in FAMS], 0)
            assert np.allclose(nets_old, br["nets"]), f"{unit}: NB-083 nets do not reproduce units()"
            fu = lambda nets: sc(equalise(0.4 * z3[sl] + 0.1 * br["ms"] + 0.5 * nets, st, 1.0, 30, False))
            V = {REF: fu(nets_old), "sh+sha alone (NB-083 45)": sc((old["sh"][m] + old["sha"][m]) / 2)}
            for a in arms:
                nets = np.mean([new[a][f][m] if f in ("sh", "sha") else old[f][m] for f in FAMS], 0)
                key = PRIMARY if a == f"B{EPOCHS}" else f"A const {a[1:]}"
                V[key] = fu(nets); V[f"sh+sha alone {a}"] = sc((new[a]["sh"][m] + new[a]["sha"][m]) / 2)
            rows += [dict(scope=scope, unit=unit, variant=k, score=s) for k, s in V.items()]
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.mean().round(4).to_string())
        for a in [c for c in t.columns if c != REF and "alone" not in c] + [c for c in t.columns if c.startswith("sh+sha alone") and "NB-083" not in c]:
            b = REF if "alone" not in a else "sh+sha alone (NB-083 45)"; dd = t[a] - t[b]; up = int((dd > 1e-12).sum())
            g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:28s} vs {b:24s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[PRIMARY]["loso"], g[PRIMARY]["known"]))
    for a in [k for k in g if k.startswith("A const")]:
        print(gate_line(f"  (diagnostic) [{a} vs {REF}]", g[a]["loso"], g[a]["known"]))


if __name__ == "__main__":
    main()
