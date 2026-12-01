"""NB-144: faster cold start for the nets (input alignment + AdaBN prior n0) on shuffled streams (review idea D, stage 1).

Basis: NB-143 - on shuffled streams a smaller re-centering prior lifts delay3 alone (+0.013 LOSO, +0.023 known at
n0 10) but not the fusion, where the nets (0.5 weight) still adapt with n0 30 in chronological order.  Here the
nets are re-run INFERENCE-ONLY (NB-083 fold checkpoints, NB-079 global checkpoints for the known sessions) in the
same seed-0 within-stream shuffle as NB-142 / NB-143, with one joint prior n0 for the causal input alignment
(run_nb070 causal_align) and causal AdaBN (run_nb083 adabn_predict): n0 in {5, 10, 30}.

Fusion (shuffled order; ms stays chronological): equalise(0.4 d3 + 0.1 ms + 0.5 nets, gamma 1, n0 dec).
  REF     = all-30: d3 n0 30 (NB-142 d3s) + nets n0 30, dec 30   (shuffle-consistent NB-110)
  PRIMARY = all-10: d3 n0 10 (NB-143)     + nets n0 10, dec 30   (pre-declared)
  others: nets-only changes, n0 5, dec n0 10.   GATE A or B vs REF (gate_line).  Kill: nothing >= +0.01 on both.
GPU inference only (18 nets x 3 priors x 9 units), RAM about 2 GB.  Resumable, one npz per unit, atomic.
"""
import os, sys, time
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
from run_nb101_phase_connectivity import gate_line  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-144"; NB142, NB143 = O / "NB-142", O / "NB-143"
PARTS83, PARTS79 = O / "NB-083/parts", O / "NB-079/parts"
N0S = (5, 10, 30)
REF, PRIMARY = "all-30", "all-10 (primary)"


def run_unit(name, d, raw, held, subj_tag):
    f = OUT / f"{name}.npz"
    if f.exists():
        print("skip", name, flush=True); return
    t0 = time.time(); pos = np.load(NB142 / f"{name}.npz")["pos"]; y142 = np.load(NB142 / f"{name}.npz")["y"]
    hi = np.flatnonzero(held)[pos]                                  # held rows in the NB-142 shuffled order
    assert np.array_equal(d["y"][hi], y142), f"{name}: shuffled order differs from NB-142"
    st = d["stream"][hi]; prior = al.window_cov(raw.astype(np.float64))[~held].mean(0)
    res = {}
    for n0 in N0S:
        al.N0 = n0; xa = al.causal_align(raw[hi], st, prior); al.N0 = 30
        for fam, (cls, _wd, _base) in FAMILIES.items():
            for suffix, x in (("", raw[hi]), ("a", xa)):
                ps = []
                for i in range(len(SEED_OFFSETS)):
                    key = f"{fam}{suffix}{i}"
                    part = PARTS79 / f"global_{key}.pt" if subj_tag is None else PARTS83 / f"{subj_tag}_{key}.pt"
                    state = torch.load(part, map_location="cpu", weights_only=True)
                    model = cls(x.shape[1]).to(dev); model(torch.from_numpy(x[:2]).to(dev)); model.load_state_dict(state); model.eval()
                    ps.append(adabn_predict(model, x, st, float(n0)))
                res[f"{fam}{suffix}_n{n0}"] = np.mean(ps, 0)
        print(f"  {name} n0 {n0}: {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); tmp = OUT / f"{name}.tmp.npz"
    np.savez(tmp, y=d["y"][hi], **res); os.replace(tmp, f); print(f"done {name}: {time.time() - t0:.0f}s", flush=True)


def main():
    assert set(FAMS) == {f + s for f in FAMILIES for s in ("", "a")}
    if not (OUT / "known.npz").exists():
        d, raw = load_all(COV_CACHE, RAW_ALL); run_unit("known", d, raw, np.isin(d["stream"], HELD_STREAMS), None); del d, raw
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    for scope, name, splits, subj in JOBS:
        if scope == "loso":
            run_unit(name, d, raw, d["subject"] == subj, f"subject_{subj}")
    del d, raw
    un = {u[1]: u for u in units()}; rows = []
    for scope, name, *_ in JOBS:
        z = np.load(OUT / f"{name}.npz"); z2 = np.load(NB142 / f"{name}.npz"); z3 = np.load(NB143 / "n0_10" / f"{name}.npz")
        z5 = np.load(NB143 / "n0_5" / f"{name}.npz"); pos = z2["pos"]; us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
        assert np.array_equal(z["y"], z2["y"]) and np.array_equal(z3["pos"], pos)
        cat = lambda f: np.concatenate([f(u) for u in us])
        ST, CTX, MS = cat(lambda u: u[3])[pos], cat(lambda u: u[4])[pos], cat(lambda u: u[6]["ms"])[pos]
        NETS = {n0: np.mean([z[f"{fam}_n{n0}"] for fam in FAMS], 0) for n0 in N0S}
        D3 = {30: z2["d3s"], 10: z3["p"], 5: z5["p"]}
        for _, unit, *_r in us:
            j = np.flatnonzero(ST == _r[1][0]); y, st, ctx = z["y"][j], ST[j], CTX[j]
            sc = lambda p: cell_mean(y, p.argmax(1), st, ctx)
            fu = lambda dn, nn, dec=30: sc(equalise(0.4 * D3[dn][j] + 0.1 * MS[j] + 0.5 * NETS[nn][j], st, 1.0, dec, False))
            V = {REF: fu(30, 30), PRIMARY: fu(10, 10), "all-5": fu(5, 5), "nets 10 only": fu(30, 10), "nets 5 only": fu(30, 5),
                 "all-10, dec 10": fu(10, 10, 10), "d3 30, nets 10, dec 10": fu(30, 10, 10),
                 **{f"nets n0 {n} alone": sc(NETS[n][j]) for n in N0S}}
            rows += [dict(scope=scope, unit=unit, variant=k, score=s) for k, s in V.items()]
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.mean().round(4).to_string())
        for a in [c for c in t.columns if c != REF and "alone" not in c] + ["nets n0 10 alone", "nets n0 5 alone"]:
            b = REF if "alone" not in a else "nets n0 30 alone"; dd = t[a] - t[b]; up = int((dd > 1e-12).sum())
            g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:24s} vs {b:16s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[PRIMARY]["loso"], g[PRIMARY]["known"]))
    fus = [k for k in g if "alone" not in k]; best = max(fus, key=lambda k: min(g[k]["loso"][0], g[k]["known"][0]))
    print(f"best {best}: LOSO {g[best]['loso'][0]:+.4f}, known {g[best]['known'][0]:+.4f} -> "
          f"{'pass' if min(g[best]['loso'][0], g[best]['known'][0]) >= 0.01 else 'KILL'} (kill bar +0.01 both)")


if __name__ == "__main__":
    main()
