"""NB-111: causal similarity-weighted refit of the order-3 delay head (subject relevance per session).

Why: the remaining loss is subject-specific class collapse (NB-085), and half the sealed test is later
sessions of participants whose first session is in the final fit.  Every head so far weights training
subjects equally (group_weights).  Re-centring removes each session's mean from the FEATURES, but the
raw (un-re-centred) log-covariance mean still identifies the subject.  NB-111 uses it to up-weight the
training subjects that look like the incoming session, and refits the delay head with those weights.
For a known participant this should pick out their own earlier session (a soft NB-079 specialist,
which failed as a hard one); for an unseen subject, its nearest neighbours.  Not tried before.

Per held stream, in acquisition order (causal: a head used from window T is fitted with windows < T):
  m_T     = mean matrix log (7 bands x 123 x 123, NOT re-centred) over the stream's first T windows
  d2_k    = ||m_T - M_k||_F^2,  M_k = training subject k's mean matrix log
  sim_k   = exp(-(d2_k - min d2) / tau),   tau = median pairwise d2 between training subjects (train only)
  w_k     = 0.5 + 0.5 * sim_k / mean(sim)                      (at least half of uniform weight)
  refit   the NB-104 head (warm start, C 1e-3) on all training windows, weights group_weights * w_k,
          at T = 30, 60, 100, 150; windows before 30 use the unweighted NB-104 head.
Features, re-centring and standardiser are NB-104's, unchanged.  The script checks that its unweighted
head reproduces NB-104's saved delay3 probabilities (max |dp| < 1e-4).

Pre-declared.  Reference: the CANDIDATE, NB-104 swap3 = equalise(0.4 delay3 + 0.1 ms + 0.5 nets)
(packaged as NB-110); NB-103 is printed for comparison.
  PRIMARY   equalise(0.4 sim3 + 0.1 ms + 0.5 nets), gamma 1, n0 30.
  STAGE 1 (--only known, run first): continue only if BOTH
            known member vs swap3 >= +0.01 with >= 3/4 up, and
            the participant's own subject gets the largest weight at the last refit in >= 3/4 streams
            (mechanism check).  Otherwise NB-111 FAILS, closed, no variants.
  GATE      all units, member vs swap3: A or B (gate_line).
  CONFIRM   a pass repeats at C 3e-4 (--C 3e-4) before any packaging decision.
CPU (4 threads).  RAM about 6 GB peak on the known unit (NB-104 5 GB + a training copy of the features).  About
5-10 min for the known unit, 25-35 min for all.  Resumable: one npz per unit, atomic.
"""
import argparse, copy, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean, featurize  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN, proba  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402
from run_nb104_multilag_delay import load, paired  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-111"
D3, D2 = O / "NB-104/delay3", O / "NB-102/delay"
N0 = 30
REFITS = (30, 60, 100, 150)
REF, NB103, PRIMARY = "NB-104 swap3", "NB-103", "sim3 (primary)"


def subject_weights(m, means, tau):
    d2 = np.array([((m - M) ** 2).sum() for M in means])
    sim = np.exp(-(d2 - d2.min()) / tau)
    return 0.5 + 0.5 * sim / sim.mean(), d2


def run_unit(scope, name, splits, subj, cache, un, C, arm):
    path = OUT / arm / f"{name}.npz"
    if path.exists():
        print("skip", arm, name, flush=True); return
    t0 = time.time()
    if splits not in cache:
        cache.clear(); cache[splits] = load(splits)
        print(f"  loaded delay3 {splits}: {cache[splits][1].shape}, matrix logs {time.time() - t0:.0f}s", flush=True)
    d, F, logc = cache[splits]
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13))
    train = ~held; D = F.shape[-1]; P = D * (D + 1) // 2; nb = F.shape[1]
    X = np.empty((len(F), nb * P))
    for b in range(nb):                                         # NB-104 features, band by band
        lb = torch.as_tensor(logc[:, b:b + 1], dtype=torch.float64); cb = torch.as_tensor(F[:, b:b + 1], dtype=torch.float64)
        X[:, b * P:(b + 1) * P] = featurize(lb, cb, d["stream"], lb[train].mean(0), np.unique(d["stream"]), None)[0]
        del lb, cb
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X -= mu; X /= sd
    ytr, str_ = d["y"][train], d["subject"][train]; wtr = group_weights(str_); Xtr = X[train]
    h0 = LogisticRegression(C=C, max_iter=500).fit(Xtr, ytr, sample_weight=wtr)
    hrow = np.flatnonzero(held); p0 = proba(h0, X[hrow])
    if C == 1e-3:
        ref = np.load(D3 / f"{name}.npz")["p"]; err = float(np.abs(p0 - ref).max())
        assert err < 1e-4, f"{name}: unweighted head does not reproduce NB-104 delay3 ({err:.2e})"
    subs = np.unique(str_)
    means = [logc[np.flatnonzero(train & (d["subject"] == k))].mean(0, dtype=np.float64).ravel() for k in subs]
    pd2 = [((means[i] - means[j]) ** 2).sum() for i in range(len(subs)) for j in range(i + 1, len(subs))]
    tau = float(np.median(pd2))
    print(f"  {name}: features + head {time.time() - t0:.0f}s, tau {tau:.1f}, training subjects {subs.tolist()}", flush=True)
    p = p0.copy(); hs = d["stream"][held]; log = []
    for s in np.unique(hs):
        loc = np.flatnonzero(hs == s); rows = hrow[loc]
        for j, T in enumerate(REFITS):
            if T >= len(rows): break
            m = logc[rows[:T]].mean(0, dtype=np.float64).ravel()             # windows < T only
            wk, d2 = subject_weights(m, means, tau)
            h = copy.deepcopy(h0); h.set_params(warm_start=True)
            h.fit(Xtr, ytr, sample_weight=wtr * wk[np.searchsorted(subs, str_)])
            end = REFITS[j + 1] if j + 1 < len(REFITS) else len(rows)
            p[loc[T:end]] = proba(h, X[rows[T:end]])
            log.append(dict(stream=int(s), T=T, top=int(subs[wk.argmax()]), wmax=float(wk.max()), wmin=float(wk.min()),
                            d2_rank_own=-1 if subj is not None else int((d2 < d2[np.searchsorted(subs, d['subject'][rows[0]])]).sum())))
        last = [l for l in log if l["stream"] == s][-1]
        print(f"    stream {s} (subject {d['subject'][rows[0]]}): last refit T {last['T']}, top subject {last['top']}"
              f" weight {last['wmax']:.2f} (min {last['wmin']:.2f}), {time.time() - t0:.0f}s", flush=True)
    yh = d["y"][held]; del X, Xtr
    us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
    assert np.array_equal(np.concatenate([u[2] for u in us]), yh), f"{name}: order mismatch with units()"
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.stem + ".tmp.npz")
    lg = pd.DataFrame(log)
    np.savez(tmp, p=p, p0=p0, y=yh, stream=hs, own=d["subject"][held], **{f"log_{c}": lg[c].to_numpy() for c in lg.columns})
    os.replace(tmp, path)
    print(f"done {arm} {name}: {time.time() - t0:.0f}s", flush=True)


def score(un, arm):
    rows, mech = [], []
    for scope, name, *_ in JOBS:
        p = OUT / arm / f"{name}.npz"
        if not p.exists(): continue
        z, z3, z2 = np.load(p), np.load(D3 / f"{name}.npz"), np.load(D2 / f"{name}.npz")
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        yy = np.concatenate([u[2] for u in us])
        assert all(np.array_equal(w["y"], yy) for w in (z, z3, z2)), f"{name}: order mismatch"
        if scope == "known":
            for s in np.unique(z["log_stream"]):
                i = np.flatnonzero(z["log_stream"] == s)[-1]; own = int(z["own"][z["stream"] == s][0])
                mech.append(dict(stream=int(s), own=own, top=int(z["log_top"][i]), own_is_top=int(z["log_top"][i]) == own))
        for u in us:
            _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
            ms, nets, s3, d3, d2 = br["ms"], br["nets"], z["p"][sl], z3["p"][sl], z2["p"][sl]
            fuse = lambda q: equalise(q, st, 1.0, N0, False); sc = lambda q: cell_mean(y, q.argmax(1), st, ctx)
            V = {NB103: sc(fuse(0.4 * d2 + 0.1 * ms + 0.5 * nets)), REF: sc(fuse(0.4 * d3 + 0.1 * ms + 0.5 * nets)),
                 PRIMARY: sc(fuse(0.4 * s3 + 0.1 * ms + 0.5 * nets)), "sim3 alone": sc(s3), "delay3 alone": sc(d3)}
            for v, s in V.items():
                rows.append(dict(scope=scope, unit=unit, variant=v, score=s))
    r = pd.DataFrame(rows)
    if r.empty:
        print("nothing to score yet"); return
    tmp = OUT / f"results_{arm}.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / f"results_{arm}.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); g = {}
    print(f"\n######## arm {arm}")
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if t.empty: continue
        print(f"\n== {scope} (n = {len(t)}) =="); print(t.round(4).to_string())
        m, up, n, se = paired(t, "sim3 alone", "delay3 alone"); print(f"  sim3 alone vs delay3 alone {m:+.4f} (SE {se:.4f}) up {up}/{n}")
        m, up, n, se = paired(t, REF, NB103); print(f"  {REF} vs NB-103 {m:+.4f} up {up}/{n}")
        m, up, n, se = paired(t, PRIMARY, NB103); print(f"  {PRIMARY} vs NB-103 {m:+.4f} up {up}/{n}")
        m, up, n, se = paired(t, PRIMARY, REF); g[scope] = (m, up, n)
        print(f"  {PRIMARY} vs {REF} {m:+.4f} (SE {se:.4f}) up {up}/{n}")
    if mech:
        mk = pd.DataFrame(mech); print("\nmechanism (known streams, last refit):"); print(mk.to_string(index=False))
        if "known" in g and arm == "main":
            m, up, n = g["known"]; nt = int(mk.own_is_top.sum())
            ok = m >= 0.01 and up >= 3 and nt >= 3
            print(f"STAGE 1 (known): member vs swap3 {m:+.4f} (>= +0.01), up {up}/{n} (>= 3), own subject top {nt}/{len(mk)} (>= 3)"
                  f" -> {'CONTINUE to all folds' if ok else 'STOP: NB-111 FAILS, closed'}")
    if len(g) == 2 and g["loso"][2] == 8:
        line = gate_line(f"GATE [{arm}: {PRIMARY} vs {REF}]", g["loso"], g["known"]); print(); print(line)
        print(f"DECISION [{arm}]: {'PASS -> ' + ('confirm with --C 3e-4' if arm == 'main' else 'packaging decision (user)') if line.endswith('PASS') else 'FAIL: NB-110 stays the candidate'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="known (stage 1, first) or S<h>")
    ap.add_argument("--C", type=float, default=1e-3, help="1e-3 main; 3e-4 confirmation")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(); un = {u[1]: u for u in units()}
    arm = "main" if a.C == 1e-3 else f"C{a.C:g}"
    if not a.score_only:
        cache = {}
        for scope, name, splits, subj in JOBS:
            if a.only is None or a.only == name:
                run_unit(scope, name, splits, subj, cache, un, a.C, arm)
    score(un, arm)


if __name__ == "__main__":
    main()
