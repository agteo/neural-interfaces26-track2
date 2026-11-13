"""NB-100: per-run cue balance as a causal prior (exact urn forward filter).

Each run is modelled as an urn of n cues per class drawn without replacement.  The filter keeps a
distribution over drawn counts d = (d0, d1, d2) (remaining r = n - d), so the prior for window t is
P(y = k | d) = (n - d_k) / (3n - t).  Output q_t(k) is proportional to sum_d alpha(d) P(k | d) l_t(k)
with l_t = p_t ** (1 / tau); the state is updated with the same weights (own posterior) or with the
true label (ceiling only).  If the urn is exhausted (t >= 3n) or the stream runs past the schedule,
the prior is uniform (q = normalised l).  State resets at every segment and stream.  Causal: q_t uses
p_1..p_t only.

Ladder:  a = true labels + true runs (ceiling, not deployable);  b = own posterior + true runs;
         c = own posterior + nominal schedule from window position (36, 36, 30, 30, 30, 30), deployable.
Primary (pre-declared): c, nominal schedule, base = NB-087 output, tau 1.  Everything else is sensitivity.
Saved outputs only (as NB-086 / NB-098a).  CPU, well under a minute, < 1 GB RAM.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb085_cell_diagnostic import units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-100"
NOMINAL = (36, 36, 30, 30, 30, 30)
REF, PRIMARY = "NB-087", "c_nom_t1"


def urn_segment(p, n, tau, y=None):
    """Exact causal urn filter over one segment.  p (L, 3) base probabilities; y given -> true history."""
    L = len(p); l = np.clip(p, 1e-12, 1.0) ** (1.0 / tau); l /= l.sum(1, keepdims=True)
    if n is None or n <= 0:
        return l
    out = np.empty_like(l); A = np.zeros((L + 2, L + 2)); A[0, 0] = 1.0
    D0, D1 = np.meshgrid(np.arange(L + 2), np.arange(L + 2), indexing="ij")
    for t in range(L):
        if t >= 3 * n:                                   # urn exhausted: uniform prior
            out[t:] = l[t:]; break
        D2 = t - D0 - D1
        pri = [np.clip(n - D, 0, None) / (3 * n - t) for D in (D0, D1, D2)]
        w = [A * pk for pk in pri]                       # joint (state, next class) under the prior
        s = np.array([wk.sum() for wk in w])
        q = s * l[t]; out[t] = q / q.sum()
        g = [w[k] * (l[t, k] if y is None else float(k == y[t])) for k in range(3)]
        B = np.zeros_like(A)
        B[1:, :] += g[0][:-1, :]; B[:, 1:] += g[1][:, :-1]; B += g[2]
        tot = B.sum()
        if tot <= 0:                                      # true label impossible under urn: drop the prior
            out[t + 1:] = l[t + 1:]; break
        A = B / tot
    return out


def segments_true(run):
    """(start, end, n) for the true runs; n = 12 for runs 1-2 (nominal 36, often short) or any run
    longer than 30 (stream 13 runs 5-6), else 10.  Position, not kept length: stream 12 run 1 kept 30
    cues with counts 11/10/9, which an n = 10 urn cannot hold."""
    segs, start = [], 0
    for i in range(1, len(run) + 1):
        if i == len(run) or run[i] != run[start]:
            segs.append((start, i, 12 if len(segs) < 2 or i - start > 30 else 10)); start = i
    return segs


def segments_schedule(L, lengths):
    segs, start = [], 0
    for ln in lengths:
        if start >= L: break
        if ln <= 0: continue
        end = min(start + ln, L); segs.append((start, end, 12 if len(segs) < 2 else 10)); start = end
    if start < L:
        segs.append((start, L, None))                     # past the schedule: no prior
    return segs


def shifted(k):
    return (NOMINAL[0] - k,) + NOMINAL[1:]                # short early run: every later boundary moves k earlier


def apply(p, stream, run, mode, tau, y=None, schedule=NOMINAL, true_streams=()):
    out = np.empty_like(p)
    for s in np.unique(stream):
        idx = np.flatnonzero(stream == s); r = run[idx]
        assert np.all(np.diff(r) >= 0), "windows not in run order within stream"
        segs = segments_true(r) if (mode == "true" or s in true_streams) else segments_schedule(len(idx), schedule)
        for a, b, n in segs:
            ii = idx[a:b]; out[ii] = urn_segment(p[ii], n, tau, None if y is None else y[ii])
    return out


def smoke_tests(p_real):
    rng = np.random.default_rng(0)
    # 1. huge urn -> base probabilities
    p = p_real[:36]; q = urn_segment(p, 10 ** 9, 1.0)
    assert np.abs(q - p / p.sum(1, keepdims=True)).max() < 1e-6, "large-n check failed"
    # 2. causality: changing windows after t leaves outputs up to t bit-identical
    for t in (0, 7, 20, 34):
        p2 = p.copy(); p2[t + 1:] = rng.dirichlet(np.ones(3), size=len(p) - t - 1)
        for n in (12, 10):
            assert np.array_equal(urn_segment(p, n, 1.0)[:t + 1], urn_segment(p2, n, 1.0)[:t + 1]), "causality failed"
    # 3. true history on a balanced 30-cue run predicts the last cue with probability 1
    y = rng.permutation(np.repeat(np.arange(3), 10)); pp = rng.dirichlet(np.ones(3), size=30)
    q = urn_segment(pp, 10, 1.0, y)
    assert abs(q[-1, y[-1]] - 1.0) < 1e-12, "true-history last-cue check failed"
    # 4. the posterior filter's prior on the first window is uniform
    assert np.allclose(urn_segment(pp, 10, 1.0)[0], pp[0] / pp[0].sum())
    print("smoke tests passed", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True); rows = []; tested = False
    for scope, unit, y, st, ctx, run, br in units():
        base = equalise(br["H"], st, 1.0, 30, False); H = br["H"]
        if not tested:
            smoke_tests(base); tested = True
        V = {REF: base,
             "a_true_t1": apply(base, st, run, "true", 1.0, y=y),
             "b_true_t1": apply(base, st, run, "true", 1.0),
             "b_true_t0.5": apply(base, st, run, "true", 0.5),
             "b_true_t2": apply(base, st, run, "true", 2.0),
             PRIMARY: apply(base, st, run, "sched", 1.0),
             "c_nom_t0.5": apply(base, st, run, "sched", 0.5),
             "c_nom_t2": apply(base, st, run, "sched", 2.0),
             "c_shift-3_t1": apply(base, st, run, "sched", 1.0, schedule=shifted(3)),
             "c_shift-6_t1": apply(base, st, run, "sched", 1.0, schedule=shifted(6)),
             "c_nom_s13true_t1": apply(base, st, run, "sched", 1.0, true_streams=(13,)),
             "H_noeq": H,
             "b_true_t1_baseH": apply(H, st, run, "true", 1.0),
             "c_nom_t1_baseH": apply(H, st, run, "sched", 1.0)}
        for v, q in V.items():
            rows.append(dict(scope=scope, unit=unit, variant=v, score=cell_mean(y, q.argmax(1), st, ctx)))
        print("done", scope, unit, flush=True)
    r = pd.DataFrame(rows); tmp = OUT / "results_nb100.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb100.csv")

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); d = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        print(f"\n== {scope} (n = {len(t)}) ==  per-unit scores"); print(t[[REF] + [c for c in t.columns if c != REF]].round(4).to_string())
        summ = []
        for v in t.columns:
            if v == REF: continue
            dd = t[v] - t[REF]; d[(scope, v)] = (dd.mean(), int((dd > 0).sum()), len(dd))
            summ.append(dict(variant=v, mean=t[v].mean(), delta=dd.mean(), se=dd.std(ddof=1) / np.sqrt(len(dd)), up=int((dd > 0).sum()), n=len(dd)))
        print(f"reference {REF} mean {t[REF].mean():.4f}"); print(pd.DataFrame(summ).round(4).to_string(index=False))

    bl, bk = d[("loso", "b_true_t1")], d[("known", "b_true_t1")]
    go = bl[0] >= 0.015 or bk[0] >= 0.02
    print(f"\nSTOP RULE (step b, true runs, tau 1): LOSO {bl[0]:+.4f}, known {bk[0]:+.4f} -> "
          f"{'continue (step b clears the bar)' if go else 'CLOSE NB-100 (step b below +0.015 LOSO and +0.02 known)'}")
    lo, kn = d[("loso", PRIMARY)], d[("known", PRIMARY)]
    a = lo[0] >= 0.02 and lo[1] >= 5 and kn[0] >= -0.01
    b = lo[0] >= -0.01 and kn[0] >= 0.02 and kn[1] >= 3
    print(f"GATE ({PRIMARY}): LOSO {lo[0]:+.4f} up {lo[1]}/{lo[2]}, known {kn[0]:+.4f} up {kn[1]}/{kn[2]}"
          f" -> A {'pass' if a else 'fail'}, B {'pass' if b else 'fail'} -> {'PASS' if a or b else 'FAIL'}")


if __name__ == "__main__":
    main()
