"""NB-129 stage 1: true-label UPPER BOUND for per-session re-fusion in member space (Fable review 2026-11-19, B).

Question: is there enough per-session headroom in re-weighting the ~9 members (delay3, ms, msa, 6 net
families) to justify a label-free version?  NB-095a found little in the 3-d fused space; NB-085's oracle
was a per-cell bias.  This asks about member weights.

Per stream (session), chronological: windows in the first half are the "calibration" part (TRUE labels,
an oracle no submission can have), the second half is scored.  Members' log-probabilities (causal AdaBN
nets as in NB-110; delay3 NB-104; ms, msa raw).  Variants, each scored on second halves only (cell mean):
  NB-110 / NB-116      fixed fusion (equalise; urn), unchanged
  oracle bias          NB-110 fused log-probs + per-class bias fitted on the first half (3 params)
  oracle weights       sum_m w_m log p_m + b, w and b fitted on the first half (9 + 3 params), L2 to the
                       fixed weights (lambda 1)
  oracle full          multinomial LR on all 27 member log-probs (C 0.1), first half
Pre-declared STOP RULE (Fable): continue to a label-free stage 2 only if oracle weights beats oracle
bias by >= +0.03 on BOTH scopes (the member-weight headroom beyond what equalise already targets) and beats
NB-116 by >= +0.03 on both scopes.  Otherwise B is closed.
CPU, < 1 GB, about 1 min.  Writes outputs/NB-129/results.csv atomically.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb085_cell_diagnostic import FAMS, HELD, N0, O, m3, meta  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb112_urn_on_delay3 import units_d3  # noqa: E402

OUT = O / "NB-129"
LAM = 1.0
W0 = np.array([0.4, 0.05, 0.05] + [0.5 / 6] * 6)        # delay3, ms, msa, 6 families: the NB-110 fusion weights


def members():
    """unit -> list of member probability arrays (ms, msa, 6 families), in units() order."""
    out, dev = {}, meta(("train", "val"))
    for f in sorted((O / "NB-083").glob("probs_subject_*.npz")):
        h = int(f.stem.split("_")[-1]); z = np.load(f); w, b = (np.load(O / f"NB-{n}/probs_subject_{h}.npz") for n in ("065", "072"))
        out[f"S{h}"] = [m3(w, "ms"), m3(b, "msa")] + [m3(z, fam, f"_adabn{N0}") for fam in FAMS]
    z = np.load(O / "NB-083/probs_known.npz"); g = np.load(O / "NB-079/global_probs.npz")
    allm = [m3(g, "ms"), m3(g, "msa")] + [m3(z, fam, f"_adabn{N0}") for fam in FAMS]
    for s, name in HELD.items():
        m = z["stream"] == s; out[name] = [a[m] for a in allm]
    return out


def softmax(a):
    a = a - a.max(1, keepdims=True); e = np.exp(a); return e / e.sum(1, keepdims=True)


def fit_bias(L, y):
    f = lambda b: -np.log(softmax(L + np.r_[0, b])[np.arange(len(y)), y] + 1e-12).mean() + 1e-3 * (b ** 2).sum()
    return np.r_[0, minimize(f, np.zeros(2), method="L-BFGS-B").x]


def fit_weights(Ls, y):
    k = len(Ls)
    def f(t):
        w, b = t[:k], np.r_[0, t[k:]]; L = sum(wi * Li for wi, Li in zip(w, Ls)) + b
        return -np.log(softmax(L)[np.arange(len(y)), y] + 1e-12).mean() + LAM * ((w - W0) ** 2).sum()
    t = minimize(f, np.r_[W0, 0, 0], method="L-BFGS-B").x
    return t[:k], np.r_[0, t[k:]]


def main():
    M = members(); rows = []
    for scope, unit, y, st, ctx, run, br, d3 in units_d3():
        mem = [d3] + M[unit]; assert all(len(p) == len(y) for p in mem)
        assert np.allclose((mem[1] + mem[2]) / 2, br["ms"]) and np.allclose(np.mean(mem[3:], 0), br["nets"]), f"{unit}: member mismatch"
        logs = [np.log(np.clip(p, 1e-9, 1)) for p in mem]
        fused = equalise(0.4 * d3 + 0.1 * br["ms"] + 0.5 * br["nets"], st, 1.0, 30, False); urn = apply(fused, st, run, "sched", 1.0)
        pred = {k: np.full(len(y), -1) for k in ("NB-110", "NB-116", "oracle bias", "oracle weights", "oracle full")}
        test = np.zeros(len(y), bool)
        for s in np.unique(st):
            idx = np.flatnonzero(st == s); h = len(idx) // 2; a, b = idx[:h], idx[h:]; test[b] = True; ya = y[a].astype(int)
            pred["NB-110"][b] = fused[b].argmax(1); pred["NB-116"][b] = urn[b].argmax(1)
            Lf = np.log(np.clip(fused, 1e-9, 1)); pred["oracle bias"][b] = (Lf[b] + fit_bias(Lf[a], ya)).argmax(1)
            w, bb = fit_weights([L[a] for L in logs], ya); pred["oracle weights"][b] = (sum(wi * L[b] for wi, L in zip(w, logs)) + bb).argmax(1)
            X = np.concatenate(logs, 1); lr = LogisticRegression(C=0.1, max_iter=2000).fit(X[a], ya)
            pred["oracle full"][b] = lr.classes_[lr.predict_proba(X[b]).argmax(1)]
        for k, p in pred.items():
            rows.append(dict(scope=scope, unit=unit, variant=k, score=cell_mean(y[test], p[test], st[test], ctx[test])))
    r = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 200); res = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} (second halves) =="); print(t.round(4).to_string())
        for a, b in (("oracle bias", "NB-116"), ("oracle weights", "oracle bias"), ("oracle weights", "NB-116"), ("oracle full", "NB-116")):
            dd = t[a] - t[b]; res[(scope, a, b)] = dd.mean()
            print(f"  {a:14s} vs {b:11s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {int((dd > 1e-12).sum())}/{len(dd)}")
    ok = all(res[(s, "oracle weights", "oracle bias")] >= 0.03 and res[(s, "oracle weights", "NB-116")] >= 0.03 for s in ("loso", "known"))
    print(f"\nSTAGE 1: {'PASS -> design label-free stage 2' if ok else 'STOP: member re-weighting headroom too small; B closed'}")


if __name__ == "__main__":
    main()
