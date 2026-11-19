"""NB-101 / NB-102 shared feature cache: one SPD matrix per window per band, from the raw windows.

Filtering is identical to the OAS covariance cache (scripts/cache_oas_covariances.py): per-window mean
removal, rfft, the brick-wall masks of filterbank_oas_logcov.py (7 bands, 1-4 ... 45-70 Hz), irfft.

Features (one file each, resumable):
  phase_re    NB-101 primary.  Analytic signal (FFT Hilbert of the band-limited spectrum), drop 30
              samples at each end, unit phasors u, P = mean_t u u^H; feature (1 - a) Re P + a I, a 0.05.
              (N, 7, 41, 41).
  phase_reim  NB-101 sensitivity.  [[Re P, -Im P], [Im P, Re P]] shrunk the same way.  (N, 7, 82, 82).
  delay       NB-102 primary.  OAS covariance (cache estimator) of [x(t); x(t + lag)], lag per band
              12, 5, 3, 2, 1, 1, 1 samples.  (N, 7, 82, 82).
  delay_lag1  NB-102 sensitivity, lag 1 in every band.
  delay3      NB-104 primary.  Order-3 embedding [x(t); x(t + lag); x(t + 2 lag)], lags as delay, OAS
              covariance (123 x 123), saved as feat_delay3.npy (1.1 GB, memory-mappable) + _meta.npz.
  delay4      NB-120 primary.  Order-4 embedding [x(t); ...; x(t + 3 lag)], lags as delay, OAS covariance
              (164 x 164), saved as feat_delay4.npy (2.0 GB, memory-mappable) + _meta.npz.  RAM about 3 GB.

Built-in check, always run first: recomputing the plain OAS covariance from the raw cache must
reproduce outputs/NB-036/oas_cov_run.npz (correlation > 0.9999 overall and per band); otherwise stop.

Order: all splits (train + val + test) in the load_all / NB-085 meta order (stream, run, onset), with
the split of every window stored, so the LOSO jobs take the train + val subset in the same order.
CPU, float32, chunks of 64 windows.  RAM: raw windows ~0.2 GB + output (0.13 GB for 41 x 41, 0.5 GB
for 82 x 82) + < 0.2 GB per chunk; peak about 1 GB.  Minutes per feature.
"""
import argparse, importlib.util, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-101"
COV_CACHE, RAW_CACHE = O / "NB-036/oas_cov_run.npz", O / "NB-056/raw_all.npz"
SPLITS = ("train", "val", "test")
META = ("y", "subject", "record", "stream", "context", "onset", "run")
SFREQ, N_TIMES, EDGE, SHRINK = 120.0, 480, 30, 0.05
LAGS = {"delay": (12, 5, 3, 2, 1, 1, 1), "delay_lag1": (1,) * 7, "delay3": (12, 5, 3, 2, 1, 1, 1), "delay4": (12, 5, 3, 2, 1, 1, 1), "delay3h": (12, 5, 3, 2, 1, 1, 1), "delay3q": (12, 5, 3, 2, 1, 1, 1)}
ORDER = {"delay": 2, "delay_lag1": 2, "delay3": 3, "delay4": 4, "delay3h": 3, "delay3q": 3}   # embedding order: [x(t); x(t + lag); ...; x(t + (order-1) lag)]
FEATURES = ("phase_re", "phase_reim", "delay", "delay_lag1", "delay3", "delay4", "delay3h", "delay3q")
NPY = ("delay3", "delay4", "delay3h", "delay3q")
SEGS = {"delay3h": 2, "delay3q": 4}   # window segments; band b, segment s stored at index SEGS * b + s                                # saved as feat_{name}.npy (memory-mappable) + feat_{name}_meta.npz
CHUNK = 64

spec = importlib.util.spec_from_file_location("fb_oas", ROOT / "tracks/bci_decoding/solvers/filterbank_oas_logcov.py")
fb = importlib.util.module_from_spec(spec); spec.loader.exec_module(fb)
OASSELF = SimpleNamespace(ridge=1e-4)                      # the solver's default ridge
oas = lambda x: fb.FilterBankOASLogCov._oas_covariance(OASSELF, x)
BANDS = fb.FilterBankOASLogCov.BANDS


def band_masks():
    f = torch.fft.rfftfreq(N_TIMES, d=1.0 / SFREQ)
    return torch.stack([((f >= lo) & (f < hi)).float() for lo, hi in BANDS])


def load():
    """Raw windows + metadata joined to the covariance cache, in NB-085 meta order (all splits)."""
    covz, rawz = np.load(COV_CACHE), np.load(RAW_CACHE)
    cov = {n: np.concatenate([covz[f"{s}_{n}"] for s in SPLITS]) for n in META + ("cov",)}
    cov["split"] = np.concatenate([np.full(len(covz[f"{s}_y"]), s) for s in SPLITS])
    raw = {n: np.concatenate([rawz[f"{s}_{n}"] for s in SPLITS]) for n in META + ("x",)}
    key = lambda d: np.rec.fromarrays([d["subject"], d["record"], d["stream"], d["run"], np.round(d["onset"], 4)],
                                      names="subject,record,stream,run,onset")
    co, ro = (np.argsort(key(d), order=("subject", "record", "stream", "run", "onset")) for d in (cov, raw))
    cov = {n: v[co] for n, v in cov.items()}; raw = {n: v[ro] for n, v in raw.items()}
    assert np.array_equal(key(cov), key(raw)) and np.array_equal(cov["y"], raw["y"]), "raw / covariance join failed"
    o = np.lexsort((cov["onset"], cov["run"], cov["stream"]))
    return {n: v[o] for n, v in cov.items()}, raw["x"][o].astype(np.float32)


def filtered_spectra(x, masks):
    x = torch.from_numpy(x); x = x - x.mean(-1, keepdim=True)
    return torch.fft.rfft(x, dim=-1), [m[None, None, :] for m in masks]


def check_covariance(d, xr, masks):
    """Plain OAS covariance from raw must reproduce the cache."""
    ref = d["cov"]; got = np.empty_like(ref)
    for a in range(0, len(xr), CHUNK):
        S, ms = filtered_spectra(xr[a:a + CHUNK], masks)
        got[a:a + CHUNK] = torch.stack([oas(torch.fft.irfft(S * m, n=N_TIMES, dim=-1)) for m in ms], 1).numpy()
    r_all = np.corrcoef(got.ravel(), ref.ravel())[0, 1]
    r_band = [np.corrcoef(got[:, b].ravel(), ref[:, b].ravel())[0, 1] for b in range(len(BANDS))]
    print(f"covariance check: r = {r_all:.6f}; per band {np.round(r_band, 6).tolist()}; "
          f"max rel err {np.abs(got - ref).max() / np.abs(ref).max():.2e}", flush=True)
    if min([r_all] + r_band) <= 0.9999:
        sys.exit("STOP: recomputed covariance does not reproduce the cache; nothing downstream is trustworthy.")


def phase_lock(S, m):
    """Complex phase-locking matrices (B, C, C) for one band."""
    h = torch.zeros(S.shape[-1]); h[0] = 1.0; h[1:N_TIMES // 2] = 2.0; h[N_TIMES // 2] = 1.0
    full = torch.zeros(S.shape[:-1] + (N_TIMES,), dtype=S.dtype); full[..., :S.shape[-1]] = S * m * h
    z = torch.fft.ifft(full, dim=-1)[..., EDGE:N_TIMES - EDGE].to(torch.complex128)
    u = z / z.abs().clamp_min(1e-12)
    return (u @ u.conj().transpose(-1, -2)) / u.shape[-1], z


def feature_chunk(name, x, masks, check=False):
    S, ms = filtered_spectra(x, masks); out = []
    for b, m in enumerate(ms):
        if name.startswith("phase"):
            P, z = phase_lock(S, m)
            if check:  # the analytic signal's real part is the band-limited signal
                xf = torch.fft.irfft(S * m, n=N_TIMES, dim=-1)[..., EDGE:N_TIMES - EDGE].double()
                assert torch.allclose(z.real, xf, atol=1e-4 * xf.abs().max().item()), "Hilbert real part mismatch"
                assert torch.allclose(P.diagonal(dim1=-2, dim2=-1).real, torch.ones(1, dtype=torch.float64), atol=1e-6)
            M = P.real if name == "phase_re" else torch.cat([torch.cat([P.real, -P.imag], -1), torch.cat([P.imag, P.real], -1)], -2)
            M = (1 - SHRINK) * M + SHRINK * torch.eye(M.shape[-1], dtype=M.dtype)
        else:
            lag, k = LAGS[name][b], ORDER[name]; xf = torch.fft.irfft(S * m, n=N_TIMES, dim=-1); L = N_TIMES - (k - 1) * lag
            if name in SEGS:   # NB-126 halves / NB-128 quarters: the same embedding on each segment of the window
                H = N_TIMES // SEGS[name]; Lh = H - (k - 1) * lag
                for a0 in range(0, N_TIMES, H):
                    out.append(oas(torch.cat([xf[..., a0 + j * lag:a0 + j * lag + Lh] for j in range(k)], 1)).float())
                continue
            M = oas(torch.cat([xf[..., j * lag:j * lag + L] for j in range(k)], 1))
        out.append(M.float())
    return torch.stack(out, 1).numpy()


def build(name, d, xr, masks):
    path = OUT / (f"feat_{name}.npy" if name in NPY else f"feat_{name}.npz")
    if path.exists():
        print("skip", name, flush=True); return
    t0 = time.time(); D = 41 if name == "phase_re" else 41 * ORDER.get(name, 2)
    feat = np.empty((len(xr), len(BANDS) * SEGS.get(name, 1), D, D), dtype=np.float32)
    for a in range(0, len(xr), CHUNK):
        feat[a:a + CHUNK] = feature_chunk(name, xr[a:a + CHUNK], masks, check=a == 0)
    smp = feat[:: max(1, len(feat) // 200)].astype(np.float64); ev = np.linalg.eigvalsh(smp)
    print(f"{name}: shape {feat.shape}, min eigenvalue over a 1/{max(1, len(feat) // 200)} sample {ev.min():.3e}, "
          f"symmetric {np.abs(smp - smp.transpose(0, 1, 3, 2)).max():.1e}", flush=True)
    assert ev.min() > 0, f"{name}: not SPD"
    if name in NPY:  # metadata first, then the big array; the .npy appearing marks completion
        mp = OUT / f"feat_{name}_meta.npz"; tmpm = mp.with_name(mp.stem + ".tmp.npz")
        np.savez(tmpm, split=d["split"], bands=np.array(BANDS), lags=np.array(LAGS[name]), order=ORDER[name], **{n: d[n] for n in META})
        os.replace(tmpm, mp)
        tmp = path.with_name(path.stem + ".tmp.npy")
        with open(tmp, "wb") as fh:
            np.save(fh, feat)
        os.replace(tmp, path)
    else:
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, feat=feat, split=d["split"], bands=np.array(BANDS), **{n: d[n] for n in META})
        os.replace(tmp, path)
    print("saved", path, f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--feature", action="append", choices=FEATURES)
    a = ap.parse_args(); names = a.feature or ["phase_re"]
    torch.set_num_threads(4); OUT.mkdir(parents=True, exist_ok=True)
    d, xr = load(); masks = band_masks()
    print(f"windows {len(xr)} ({', '.join(f'{s} {(d['split'] == s).sum()}' for s in SPLITS)})", flush=True)
    check_covariance(d, xr, masks); del d["cov"]
    for name in names:
        build(name, d, xr, masks)


if __name__ == "__main__":
    main()
