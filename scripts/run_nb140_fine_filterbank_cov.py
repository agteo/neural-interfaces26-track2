"""NB-140: fine filter-bank covariance branch (13 narrow bands) as a fourth NB-116 member (2026-11-20).

Basis: every covariance branch (covbal, delay3) uses the same 7 broad bands (1-4, 4-8, 8-13, 13-20, 20-30,
30-45, 45-70 Hz).  Band changes were only ablated in NB-034/035, before per-session re-centering existed; a
finer bank was never tried.  NB-139 showed fine per-channel power alone carries no extra pair information,
but narrow-band cross-channel (spatial) structure is untested: e.g. mu (8-10) vs upper alpha (10-13) and
low vs high beta have different topographies, which the broad bands average.

Bands (13): 1-3, 3-5, 5-7, 7-9, 9-11, 11-13, 13-16, 16-20, 20-25, 25-30, 30-38, 38-45, 45-70 Hz.
Pipeline identical to the covariance branches: per-window mean removal, rfft brick-wall mask, irfft, OAS
covariance (solver estimator, ridge 1e-4) -> matrix log -> causal per-session re-centering (featurize, n0 30)
-> standardise on training rows -> LR C 1e-3, subject-balanced.  Control: the same pipeline on the 7 broad
bands (plain covariance; same code path), so "alone" comparisons are like for like.
Units = NB-095 JOBS (8 LOSO folds + P04/P10 later sessions).

Pre-declared PRIMARY: NB-140 = urn(equalise(0.9 raw116 + 0.1 p_fine)), raw116 = 0.4 d3 + 0.1 ms + 0.5 nets.
GATE A or B vs NB-116 (gate_line); worth packaging only on gate A (LOSO >= +0.02), since NB-116 sealed showed
small dev gains do not transfer.  Diagnostics (not promotable): fine alone vs broad alone, 0.2 weight.

CPU (4 threads), about 2 GB RAM peak, a few minutes.  Resumable (feature cache + npz per unit), atomic.
Run:  .venv\\Scripts\\python.exe scripts\\run_nb140_fine_filterbank_cov.py
"""
import os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_nb101_feature_cache import load as load_raw, oas, filtered_spectra, N_TIMES, SFREQ, BANDS as BROAD  # noqa: E402
from run_nb040_robust_session_reference_cv import cell_mean, featurize, log_cov_all  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb085_cell_diagnostic import meta, units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-140"; D3 = O / "NB-104/delay3"
C, CHUNK = 1e-3, 64
FINE = ((1, 3), (3, 5), (5, 7), (7, 9), (9, 11), (11, 13), (13, 16), (16, 20), (20, 25), (25, 30), (30, 38), (38, 45), (45, 70))
BANKS = {"fine": FINE, "broad": tuple(BROAD)}
REF, PRIMARY = "NB-116", "NB-140 (primary)"
META = ("y", "subject", "stream", "context", "onset", "run")


def masks(bands):
    f = torch.fft.rfftfreq(N_TIMES, d=1.0 / SFREQ)
    return torch.stack([((f >= lo) & (f < hi)).float() for lo, hi in bands])


def build_cache():
    todo = [b for b in BANKS if not (OUT / f"feat_{b}.npz").exists()]
    if not todo:
        print("skip feature caches", flush=True); return
    t0 = time.time(); d, xr = load_raw(); OUT.mkdir(parents=True, exist_ok=True)
    for b in todo:
        mk = masks(BANKS[b]); F = np.empty((len(xr), len(mk), 41, 41), dtype=np.float32)
        for a in range(0, len(xr), CHUNK):
            S, ms = filtered_spectra(xr[a:a + CHUNK], mk)
            F[a:a + CHUNK] = torch.stack([oas(torch.fft.irfft(S * m, n=N_TIMES, dim=-1)) for m in ms], 1).numpy()
        ev = np.linalg.eigvalsh(F[::50].astype(np.float64)); assert ev.min() > 0, f"{b}: not SPD"
        tmp = OUT / f"feat_{b}.tmp.npz"; np.savez(tmp, feat=F, split=d["split"], **{n: d[n] for n in META})
        os.replace(tmp, OUT / f"feat_{b}.npz"); print(f"{b}: {F.shape}, min eig {ev.min():.2e}, {time.time() - t0:.0f}s", flush=True)


def load(bank, splits):
    z = np.load(OUT / f"feat_{bank}.npz"); keep = np.isin(z["split"], splits); m = meta(splits)
    d = {n: z[n][keep] for n in META}
    for n in ("y", "subject", "stream", "run"):
        assert np.array_equal(d[n], m[n]), f"{bank} {splits}: {n} order differs from the NB-085 meta"
    assert np.allclose(d["onset"], m["onset"])
    F = z["feat"][keep]; return d, F, log_cov_all(F)


def run_unit(bank, name, splits, subj, cache):
    f = OUT / bank / f"{name}.npz"
    if f.exists():
        print("skip", bank, name, flush=True); return
    t0 = time.time()
    if (bank, splits) not in cache:
        cache.clear(); cache[(bank, splits)] = load(bank, splits)
    d, F, logc = cache[(bank, splits)]
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13)); train = ~held
    D = F.shape[-1]; P = D * (D + 1) // 2; nb = F.shape[1]; X = np.empty((len(F), nb * P))
    for b in range(nb):
        lb = torch.as_tensor(logc[:, b:b + 1], dtype=torch.float64); cb = torch.as_tensor(F[:, b:b + 1], dtype=torch.float64)
        X[:, b * P:(b + 1) * P] = featurize(lb, cb, d["stream"], lb[train].mean(0), np.unique(d["stream"]), None)[0]; del lb, cb
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X -= mu; X /= sd
    h = LogisticRegression(C=C, max_iter=500).fit(X[train], d["y"][train], sample_weight=group_weights(d["subject"][train]))
    p = np.zeros((held.sum(), 3)); p[:, h.classes_.astype(int)] = h.predict_proba(X[held]); del X
    f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_name(f"{name}.tmp.npz")
    np.savez(tmp, p=p, y=d["y"][held]); os.replace(tmp, f); print(f"done {bank} {name}: {time.time() - t0:.0f}s", flush=True)


def main():
    build_cache(); cache = {}
    for bank in BANKS:
        for scope, name, splits, subj in JOBS:
            run_unit(bank, name, splits, subj, cache)
    cache.clear(); un = {u[1]: u for u in units()}; rows = []
    for scope, name, *_ in JOBS:
        z3 = np.load(D3 / f"{name}.npz")["p"]; zf = np.load(OUT / "fine" / f"{name}.npz"); zb = np.load(OUT / "broad" / f"{name}.npz")
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        y_all = np.concatenate([u[2] for u in us])
        assert np.array_equal(y_all, zf["y"]) and np.array_equal(y_all, zb["y"]), f"{name}: order mismatch"
        for _, unit, y, st, ctx, run, br in us:
            n = len(y); sl = slice(off, off + n); off += n
            raw = 0.4 * z3[sl] + 0.1 * br["ms"] + 0.5 * br["nets"]; pf, pb = zf["p"][sl], zb["p"][sl]
            fin = lambda p: apply(equalise(p, st, 1.0, 30, False), st, run, "sched", 1.0)
            sc = lambda p: cell_mean(y, p.argmax(1), st, ctx)
            V = {REF: sc(fin(raw)), PRIMARY: sc(fin(0.9 * raw + 0.1 * pf)), "fine w0.2": sc(fin(0.8 * raw + 0.2 * pf)),
                 "broad w0.1 (control)": sc(fin(0.9 * raw + 0.1 * pb)),
                 "fine alone": sc(pf), "broad alone": sc(pb), "d3 alone": sc(z3[sl])}
            rows += [dict(scope=scope, unit=unit, variant=k, score=s) for k, s in V.items()]
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 220); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.round(4).T.to_string())
        print("  means:", {k: round(float(v), 4) for k, v in t.mean().items()})
        for a, b in ((PRIMARY, REF), ("fine w0.2", REF), ("broad w0.1 (control)", REF), ("fine alone", "broad alone"), ("fine alone", "d3 alone")):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum()); g.setdefault((a, b), {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:22s} vs {b:11s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[(PRIMARY, REF)]["loso"], g[(PRIMARY, REF)]["known"]))


if __name__ == "__main__":
    main()
