"""NB-139: non-covariance spectral-shape and complexity features for SUB vs WORD (last-day screen, 2026-11-20).

Basis: SUB-WORD is NB-116's weakest pair (NB-137); every route that re-used the covariance / delay3 / net
information on that pair failed (NB-137b, NB-138).  So the test here is whether information the covariance
family cannot express separates the two cognitive tasks:
  A  fine log-PSD, Welch (Hann 120 samples = 1 s, step 60), 1-Hz bins 1..45 Hz, per channel (41 x 45).
     The covariance branches only see 7 broad bands; peak-frequency shifts (theta / alpha) are invisible there.
  B  complexity, per channel: log Hjorth mobility and complexity (1-45 Hz), normalised spectral entropy
     (1-45 Hz), permutation entropy order 4 at delay 1 and 3 samples (41 x 5).
  C  aperiodic fit, per channel: log-log slope and offset over 2-40 Hz excluding 7-14 Hz (41 x 2).
All features are window-local; then causal per-session re-centering exactly as the covariance branches
(reference starts at the training mean, ref += (x_t - ref) / (N0 + t + 1), feature = x_t - ref), then
standardise on training windows.  Units = NB-095 JOBS (8 LOSO folds + P04/P10 later sessions).

Per unit: 3-class LR (C 1e-3, subject-balanced) -> p_new; binary SUB-vs-WORD LR (same) -> r = P(WORD | pair).
Group ablations (A, B, C alone, 3-class) are diagnostics only.

Pre-declared (one primary, one secondary; nothing else is promotable):
  PRIMARY    NB-139  = urn(equalise(0.9 raw116 + 0.1 p_new)),  raw116 = 0.4 d3 + 0.1 ms + 0.5 nets.
  SECONDARY  NB-139p = NB-116 with the fused SUB+WORD mass re-split by a product of experts on the pair:
             r' = f r / (f r + (1 - f)(1 - r)), f = fused P(WORD | pair).  Promotable only through gate A.
GATE A or B vs NB-116 (gate_line).  Given NB-116 sealed showed dev gains of +0.005-0.015 do not transfer,
a package is only worth discussing on gate A (LOSO >= +0.02).
Feasibility read-out: pairwise SUB/WORD balanced accuracy of the binary expert vs d3 (0.62 LOSO) and nets.

CPU only (4 threads), RAM about 2 GB peak, minutes.  Resumable: feature cache and one npz per unit,
written atomically (tmp + os.replace).  Run:  .venv\\Scripts\\python.exe scripts\\run_nb139_sub_word_spectral_shape.py
"""
import math, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_nb101_feature_cache import load as load_raw, N_TIMES, SFREQ  # noqa: E402
from run_nb040_robust_session_reference_cv import cell_mean, N0  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb085_cell_diagnostic import meta, units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-139"; D3 = O / "NB-104/delay3"; FEAT = OUT / "feat.npz"
C = 1e-3; CHUNK = 64
REF, PRIMARY, SECONDARY = "NB-116", "NB-139 (primary)", "NB-139p (pair PoE)"
SEG, STEP, FMAX = 120, 60, 45           # Welch: 1-s Hann segments, 50 % overlap -> 1-Hz bins
PE_ORDER, PE_DELAYS = 4, (1, 3)


# ---------------------------------------------------------------- features (window-local)
def welch(x):
    """(B, C, T) -> log10 power in 1-Hz bins 1..FMAX, plus the linear power (B, C, FMAX)."""
    w = torch.hann_window(SEG, periodic=True, dtype=x.dtype)
    seg = x.unfold(-1, SEG, STEP) * w                           # (B, C, S, SEG)
    pw = (torch.fft.rfft(seg, dim=-1).abs() ** 2).mean(-2)      # (B, C, SEG // 2 + 1); bin k = k Hz
    pw = pw[..., 1:FMAX + 1].clamp_min(1e-20)
    return torch.log10(pw), pw


def bandlimit(x, lo=1.0, hi=45.0):
    f = torch.fft.rfftfreq(N_TIMES, d=1.0 / SFREQ); m = ((f >= lo) & (f < hi)).to(x.dtype)
    return torch.fft.irfft(torch.fft.rfft(x, dim=-1) * m, n=N_TIMES, dim=-1)


def perm_entropy(x, order, delay):
    """Normalised permutation entropy per (B, C)."""
    L = x.shape[-1] - (order - 1) * delay
    emb = torch.stack([x[..., j * delay:j * delay + L] for j in range(order)], -1)          # (B, C, L, order)
    rank = emb.argsort(-1); code = (rank * (order ** torch.arange(order))).sum(-1)          # unique per permutation
    B, Ch = x.shape[:2]; npat = order ** order
    code = code + npat * torch.arange(B * Ch).reshape(B, Ch, 1)
    cnt = torch.bincount(code.flatten(), minlength=B * Ch * npat).reshape(B, Ch, npat).double()
    p = cnt / cnt.sum(-1, keepdim=True); h = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
    return h / np.log(float(math.factorial(order)))


def aperiodic(logp):
    f = torch.arange(1, FMAX + 1, dtype=logp.dtype); keep = (f >= 2) & (f <= 40) & ~((f >= 7) & (f <= 14))
    lx = torch.log10(f[keep]); ly = logp[..., keep]; xm = lx.mean()
    slope = ((lx - xm) * (ly - ly.mean(-1, keepdim=True))).sum(-1) / ((lx - xm) ** 2).sum()
    return slope, ly.mean(-1) - slope * xm


def features(x):
    x = torch.from_numpy(x).double(); x = x - x.mean(-1, keepdim=True)
    logp, pw = welch(x)
    xb = bandlimit(x); dx = torch.diff(xb, dim=-1); ddx = torch.diff(dx, dim=-1)
    v0, v1, v2 = xb.var(-1), dx.var(-1), ddx.var(-1)
    mob = torch.sqrt(v1 / v0); comp = torch.sqrt(v2 / v1) / mob
    p = pw / pw.sum(-1, keepdim=True); sent = -(p * torch.log(p)).sum(-1) / np.log(FMAX)
    pe = [perm_entropy(xb, PE_ORDER, d) for d in PE_DELAYS]
    slope, off = aperiodic(logp)
    A = logp.flatten(1)
    Bf = torch.stack([torch.log(mob), torch.log(comp), sent] + pe, -1).flatten(1)
    Cf = torch.stack([slope, off], -1).flatten(1)
    return A.numpy(), Bf.numpy(), Cf.numpy()


def build_cache():
    if FEAT.exists():
        print("skip feature cache", flush=True); return
    t0 = time.time(); d, xr = load_raw(); parts = [[], [], []]
    for a in range(0, len(xr), CHUNK):
        for k, v in enumerate(features(xr[a:a + CHUNK])):
            parts[k].append(v.astype(np.float32))
    A, Bf, Cf = (np.concatenate(v) for v in parts)
    for n, v in (("A", A), ("B", Bf), ("C", Cf)):
        assert np.isfinite(v).all(), f"group {n}: non-finite features"
    print(f"features: A {A.shape}, B {Bf.shape}, C {Cf.shape}, {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); tmp = OUT / "feat.tmp.npz"
    np.savez(tmp, A=A, B=Bf, C=Cf, split=d["split"], **{n: d[n] for n in ("y", "subject", "stream", "context", "onset", "run")})
    os.replace(tmp, FEAT)


def load(splits):
    z = np.load(FEAT); keep = np.isin(z["split"], splits); m = meta(splits)
    d = {n: z[n][keep] for n in ("y", "subject", "stream", "run", "onset")}
    for n in ("y", "subject", "stream", "run"):
        assert np.array_equal(d[n], m[n]), f"NB-139 {splits}: {n} order differs from the NB-085 meta"
    assert np.allclose(d["onset"], m["onset"])
    G = {g: z[g][keep].astype(np.float64) for g in "ABC"}
    return d, G


# ---------------------------------------------------------------- causal re-centering + heads
def recenter(X, stream, m_train):
    out = np.empty_like(X)
    for s in np.unique(stream):
        ref = m_train.copy()
        for t, i in enumerate(np.flatnonzero(stream == s)):
            ref = ref + (X[i] - ref) / (N0 + t + 1); out[i] = X[i] - ref
    return out


def causal_check(X, stream, m_train):
    i = np.flatnonzero(stream == stream[0])[:8]; Y = X.copy(); Y[i[-1]] *= 1.05
    assert np.allclose(recenter(X[i], stream[i], m_train)[:-1], recenter(Y[i], stream[i], m_train)[:-1]), "future leaks"


def design(G, groups, d, train):
    X = np.concatenate([G[g] for g in groups], 1); mt = X[train].mean(0)
    X = recenter(X, d["stream"], mt); mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    return (X - mu) / sd


def lr3(X, y, w, train, held):
    h = LogisticRegression(C=C, max_iter=1000).fit(X[train], y[train], sample_weight=w)
    p = np.zeros((held.sum(), 3)); p[:, h.classes_.astype(int)] = h.predict_proba(X[held]); return p


def run_unit(name, splits, subj, cache):
    f = OUT / f"{name}.npz"
    if f.exists():
        print("skip", name, flush=True); return
    t0 = time.time()
    if splits not in cache:
        cache.clear(); cache[splits] = load(splits)
    d, G = cache[splits]
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13)); train = ~held
    y = d["y"]; w = group_weights(d["subject"][train]); res = {}
    X = design(G, "ABC", d, train)
    causal_check(np.concatenate([G[g] for g in "ABC"], 1), d["stream"], np.zeros(X.shape[1]))
    res["p"] = lr3(X, y, w, train, held)
    pair = train & np.isin(y, (1, 2))
    h = LogisticRegression(C=C, max_iter=1000).fit(X[pair], (y[pair] == 2).astype(int), sample_weight=group_weights(d["subject"][pair]))
    res["r"] = h.predict_proba(X[held])[:, 1]
    for g in "ABC":
        res[f"p_{g}"] = lr3(design(G, g, d, train), y, w, train, held)
    OUT.mkdir(parents=True, exist_ok=True); tmp = OUT / f"{name}.tmp.npz"
    np.savez(tmp, y=y[held], **res); os.replace(tmp, f); print(f"done {name}: {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- scoring
def poe(p, r):
    q = p.copy(); m = p[:, 1] + p[:, 2]; f = p[:, 2] / (m + 1e-12)
    rr = f * r / (f * r + (1 - f) * (1 - r) + 1e-12); q[:, 1] = m * (1 - rr); q[:, 2] = m * rr; return q


def main():
    build_cache(); cache = {}
    for scope, name, splits, subj in JOBS:
        run_unit(name, splits, subj, cache)
    cache.clear(); un = {u[1]: u for u in units()}; rows = []
    for scope, name, *_ in JOBS:
        z3 = np.load(D3 / f"{name}.npz")["p"]; zn = np.load(OUT / f"{name}.npz")
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        assert np.array_equal(np.concatenate([u[2] for u in us]), zn["y"]), f"{name}: order mismatch"
        for _, unit, y, st, ctx, run, br in us:
            n = len(y); sl = slice(off, off + n); off += n
            raw = 0.4 * z3[sl] + 0.1 * br["ms"] + 0.5 * br["nets"]; pn = zn["p"][sl]; r = zn["r"][sl]
            fin = lambda p: apply(equalise(p, st, 1.0, 30, False), st, run, "sched", 1.0)
            sc = lambda p: cell_mean(y, p.argmax(1), st, ctx)
            m = np.isin(y, (1, 2))
            pb = lambda q: np.mean([np.mean((q[m] > 0.5)[y[m] == k] == (k == 2)) for k in (1, 2)])   # q = P(WORD | pair)
            ratio = lambda p: p[:, 2] / (p[:, 1] + p[:, 2] + 1e-12)
            V = {REF: sc(fin(raw)), PRIMARY: sc(fin(0.9 * raw + 0.1 * pn)), SECONDARY: sc(fin(poe(raw, r))),
                 "new alone": sc(pn), "A psd alone": sc(zn["p_A"][sl]), "B complexity alone": sc(zn["p_B"][sl]),
                 "C aperiodic alone": sc(zn["p_C"][sl]), "d3 alone": sc(z3[sl]),
                 "pair: expert": pb(r), "pair: d3": pb(ratio(z3[sl])), "pair: nets": pb(ratio(br["nets"])),
                 "pair: fused": pb(ratio(raw)),
                 # complementarity: share of pair windows the fused model gets wrong that the expert gets right
                 "pair: rescue rate": np.mean(((r > 0.5) == (y == 2))[m & ((ratio(raw) > 0.5) != (y == 2))])}
            rows += [dict(scope=scope, unit=unit, variant=k, score=s) for k, s in V.items()]
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.round(4).T.to_string())
        print("  means:", {k: round(v, 4) for k, v in t.mean().items()})
        for a, b in ((PRIMARY, REF), (SECONDARY, REF), ("new alone", "d3 alone"), ("pair: expert", "pair: d3"), ("pair: expert", "pair: nets")):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum()); g.setdefault((a, b), {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:20s} vs {b:10s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[(PRIMARY, REF)]["loso"], g[(PRIMARY, REF)]["known"]))
    print(gate_line(f"GATE [{SECONDARY} vs {REF}] (A only promotable)", g[(SECONDARY, REF)]["loso"], g[(SECONDARY, REF)]["known"]))


if __name__ == "__main__":
    main()
