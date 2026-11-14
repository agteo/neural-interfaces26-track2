"""NB-106: signed low-frequency time-domain branch as a member of the NB-103 fusion.

Every current branch is blind to the signed, time-locked waveform. The covariance branches discard sign
and phase, the Shallow / FB nets use log-power, and the multiscale net pools globally. Feedback starts
inside the window, and dropping 1-4 Hz hurt earlier, so slow signed activity may carry class information.

Feature (per window; causal, stateless except the per-session reference):
  remove the per-window channel mean -> FFT band-pass [lo, 8) Hz (brick-wall) -> decimate by averaging
  blocks of 6 samples (120 -> 20 Hz) -> 41 x 80 = 3,280 values.
  Causal per-session re-centring, as the covbal branch: reference = mean training feature (prior weight
  N0 30), updated with each window in acquisition order (current window included), feature minus the
  reference.  Then standardise on training rows and LogisticRegression(C 1e-3, max_iter 1000) with
  subject-balanced weights (group_weights).
Variants:   td      lo = 0 Hz (keeps within-window drift)   PRIMARY branch
            td1     lo = 1 Hz                                sensitivity (is the gain drift?)
            td_nrc  lo = 0 Hz, no re-centring                sensitivity (is re-centring needed?)
Reference: NB-103 (submitted, sealed 0.752) = equalise(0.4 delay + 0.1 ms + 0.5 nets), gamma 1, n0 30.

Pre-declared:
  PRIMARY  member   equalise(0.3 delay + 0.1 td + 0.1 ms + 0.5 nets)
  precondition: td alone LOSO mean >= 0.50 (NB-101 lesson: a branch much weaker than covbal adds nothing)
  gate vs NB-103 (paired; pass if either): A LOSO >= +0.02, >= 5/8 up, known >= -0.01;
                                           B LOSO >= -0.01, known >= +0.02, >= 3/4 up.
  sensitivity (not promotable): the same fusion with td1 / td_nrc; td alone vs delay / covbal alone;
  error overlap with NB-103.
CPU only, about 1.5 GB RAM, a few minutes in all.  Resumable: one npz per (variant, unit), atomic.
"""
import argparse, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_nb101_feature_cache import load as load_raw  # noqa: E402
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb085_cell_diagnostic import meta, units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN, proba  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-106"
DELAY = O / "NB-102/delay"
SFREQ, N_TIMES, HI, BLOCK, N0, C = 120.0, 480, 8.0, 6, 30, 1e-3
VARIANTS = {"td": (0.0, True), "td1": (1.0, True), "td_nrc": (0.0, False)}   # name: (lo Hz, re-centre)
REF, PRIMARY = "NB-103", "member td (primary)"


def lowfreq(x, lo):
    """(N, 41, 480) float32 -> (N, 41 * 80) float64: signed band-limited waveform, decimated."""
    out = []
    f = torch.fft.rfftfreq(N_TIMES, d=1.0 / SFREQ); mask = ((f >= lo) & (f < HI)).double()
    for a in range(0, len(x), 256):
        v = torch.from_numpy(x[a:a + 256]).double(); v = v - v.mean(-1, keepdim=True)
        v = torch.fft.irfft(torch.fft.rfft(v, dim=-1) * mask, n=N_TIMES, dim=-1)
        out.append(v.reshape(v.shape[0], v.shape[1], -1, BLOCK).mean(-1).flatten(1).numpy())
    return np.concatenate(out)


def recentre(F, stream, prior):
    """Causal per-session re-centring; F is in acquisition order within each stream."""
    G = np.empty_like(F)
    for s in np.unique(stream):
        ref = prior.copy()
        for t, i in enumerate(np.flatnonzero(stream == s)):
            ref += (F[i] - ref) / (N0 + t + 1); G[i] = F[i] - ref
    return G


def causal_check(F, prior):
    """Changing a later window must not change earlier features."""
    st = np.zeros(8, int); a = recentre(F[:8].copy(), st, prior); G = F[:8].copy(); G[-1] *= 1.05
    assert np.allclose(a[:-1], recentre(G, st, prior)[:-1]), "re-centring is not causal"


def run_unit(scope, name, splits, subj, cache, un):
    todo = [v for v in VARIANTS if not (OUT / v / f"{name}.npz").exists()]
    if not todo:
        print("skip", name, flush=True); return
    t0 = time.time(); keep = np.isin(cache["d"]["split"], splits)
    d = {n: cache["d"][n][keep] for n in ("y", "subject", "stream", "context", "run")}; m = meta(splits)
    for n in ("y", "subject", "stream", "run"):
        assert np.array_equal(d[n], m[n]), f"{name}: {n} order differs from the NB-085 meta"
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13)); train = ~held
    us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
    assert np.array_equal(np.concatenate([u[2] for u in us]), d["y"][held]), f"{name}: order mismatch with units()"
    for v in todo:
        lo, rc = VARIANTS[v]
        if lo not in cache:
            cache[lo] = lowfreq(cache["x"], lo)
        F = cache[lo][keep]
        prior = F[train].mean(0)
        if rc:
            causal_check(F, prior); F = recentre(F, d["stream"], prior)
        mu, sd = F[train].mean(0), F[train].std(0) + 1e-6; F = (F - mu) / sd
        h = LogisticRegression(C=C, max_iter=1000).fit(F[train], d["y"][train], sample_weight=group_weights(d["subject"][train]))
        path = OUT / v / f"{name}.npz"; path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, p=proba(h, F[held]), y=d["y"][held], stream=d["stream"][held], n_iter=h.n_iter_); os.replace(tmp, path)
        print(f"done {v} {name}: dim {F.shape[1]}, n_iter {int(h.n_iter_.max())}, {time.time() - t0:.0f}s", flush=True)


def paired(t, a, b):
    dd = t[a] - t[b]; return dd.mean(), int((dd > 1e-12).sum()), len(dd), dd.std(ddof=1) / np.sqrt(len(dd))


def score(un):
    rows = []
    for scope, name, *_ in JOBS:
        paths = {v: OUT / v / f"{name}.npz" for v in VARIANTS}
        if not all(p.exists() for p in paths.values()): continue
        z = {v: np.load(p) for v, p in paths.items()}; zd = np.load(DELAY / f"{name}.npz")
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        yy = np.concatenate([u[2] for u in us])
        assert all(np.array_equal(z[v]["y"], yy) for v in VARIANTS) and np.array_equal(zd["y"], yy), f"{name}: order mismatch"
        for u in us:
            _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
            cb, ms, nets, d2 = br["covbal"], br["ms"], br["nets"], zd["p"][sl]; td = {v: z[v]["p"][sl] for v in VARIANTS}
            fuse = lambda q: equalise(q, st, 1.0, N0, False); sc = lambda q: cell_mean(y, q.argmax(1), st, ctx)
            ref = fuse(0.4 * d2 + 0.1 * ms + 0.5 * nets); rr, nr = ref.argmax(1) == y, td["td"].argmax(1) == y
            V = {REF: sc(ref), PRIMARY: sc(fuse(0.3 * d2 + 0.1 * td["td"] + 0.1 * ms + 0.5 * nets)),
                 "member td1": sc(fuse(0.3 * d2 + 0.1 * td["td1"] + 0.1 * ms + 0.5 * nets)),
                 "member td_nrc": sc(fuse(0.3 * d2 + 0.1 * td["td_nrc"] + 0.1 * ms + 0.5 * nets)),
                 "td alone": sc(td["td"]), "td1 alone": sc(td["td1"]), "td_nrc alone": sc(td["td_nrc"]),
                 "delay alone": sc(d2), "covbal alone": sc(cb),
                 "right where NB-103 wrong": np.mean(nr & ~rr), "wrong where NB-103 right": np.mean(~nr & rr)}
            for v, s in V.items():
                rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows)
    if r.empty:
        print("nothing to score yet"); return
    tmp = OUT / "results_nb106.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb106.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); g, alone = {}, {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if t.empty: continue
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string())
        for v in (PRIMARY, "member td1", "member td_nrc"):
            m, up, n, se = paired(t, v, REF); g.setdefault(v, {})[scope] = (m, up, n)
            print(f"  {v:22s} vs NB-103 {m:+.4f} (SE {se:.4f}) up {up}/{n}")
        alone[scope] = t["td alone"].mean()
        print(f"  alone: td {t['td alone'].mean():.4f}, td1 {t['td1 alone'].mean():.4f}, td_nrc {t['td_nrc alone'].mean():.4f};"
              f" delay {t['delay alone'].mean():.4f}, covbal {t['covbal alone'].mean():.4f}")
        print(f"  right-where-NB-103-wrong {t['right where NB-103 wrong'].mean():.3f}, wrong-where-NB-103-right {t['wrong where NB-103 right'].mean():.3f}")
    if len(alone) < 2 or g[PRIMARY].get("loso", (0, 0, 0))[2] < 8:
        print("\nincomplete: not all units scored yet"); return
    pre = alone["loso"] >= 0.50
    print(f"\nPRECONDITION td alone LOSO {alone['loso']:.4f} (>= 0.50) -> {'met' if pre else 'NOT met'}")
    lines = {v: gate_line(f"{'GATE' if v == PRIMARY else 'sensitivity'} [{v}]", g[v]["loso"], g[v]["known"]) for v in g}
    [print(l) for l in lines.values()]
    ok = pre and lines[PRIMARY].endswith("PASS")
    print(f"\nDECISION: {'NB-106 PASSES vs NB-103 -> confirmation re-fit, then user decision' if ok else 'NB-106 FAILS; NB-103 stays the candidate'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="one unit name, e.g. S0 or known")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(); un = {u[1]: u for u in units()}
    if not a.score_only:
        d, x = load_raw(); del d["cov"]; cache = {"d": d, "x": x}
        print(f"windows {len(x)}", flush=True)
        for scope, name, splits, subj in JOBS:
            if a.only is None or a.only == name:
                run_unit(scope, name, splits, subj, cache, un)
    score(un)


if __name__ == "__main__":
    main()
