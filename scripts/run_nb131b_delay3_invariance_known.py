"""NB-131 stage 0b: does the delay3 branch's invariance cap the KNOWN participants?  (CPU refits, known unit)

Stage 0 (score-only) showed the nets' invariance (alignment, AdaBN) HELPS the known units too.  The remaining
invariance steps live in the delay3 head:
  (i)   per-session causal re-centering of the log-covariances (featurize / session_features)
  (ii)  subject-balanced sample weights (each participant counts once, so P04/P10's three sessions count as one)
Variants of the known-unit delay3 head (train = all streams except P04/P10 s2/s3; test = those 4 streams):
  ref        NB-104 delay3 (re-centering, subject-balanced) - recomputed here as a check
  norc       no re-centering: plain log-Euclidean tangent vectors (upper triangle of the matrix log)
  win        re-centering, uniform per-window weights
  sess       re-centering, session-balanced weights (each training stream counts once)
Each in NB-116's fusion: urn(equalise(0.4 d3' + 0.1 ms + 0.5 nets)).
Pre-declared: a variant goes to stage 1 (LOSO cost) only if its fusion beats NB-116 on known by >= +0.02 with
>= 3/4 up.  Otherwise the known-participant invariance hypothesis is closed for this stack.
CPU (4 threads), about 5 GB RAM, 4 fits, about 10-15 min.  Resumable (npz per variant), atomic.
"""
import os, sys, time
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
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb104_multilag_delay import load  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-131/delay3_known"; D3 = O / "NB-104/delay3"
C = 1e-3
VARS = ("ref", "norc", "win", "sess")


def main():
    un = {u[1]: u for u in units()}; job = [j for j in JOBS if j[0] == "known"][0]; _, name, splits, _ = job
    us = [un[k] for k in KNOWN]; todo = [v for v in VARS if not (OUT / f"{v}.npz").exists()]
    if todo:
        t0 = time.time(); d, F, logc = load(splits); held = np.isin(d["stream"], (4, 5, 12, 13)); train = ~held
        D = F.shape[-1]; P = D * (D + 1) // 2; nb = F.shape[1]; iu = np.triu_indices(D)
        for v in todo:
            X = np.empty((len(F), nb * P))
            for b in range(nb):
                if v == "norc":
                    X[:, b * P:(b + 1) * P] = logc[:, b][:, iu[0], iu[1]]
                else:
                    lb = torch.as_tensor(logc[:, b:b + 1], dtype=torch.float64); cb = torch.as_tensor(F[:, b:b + 1], dtype=torch.float64)
                    X[:, b * P:(b + 1) * P] = featurize(lb, cb, d["stream"], lb[train].mean(0), np.unique(d["stream"]), None)[0]; del lb, cb
            mu, sd = X[train].mean(0), X[train].std(0) + 1e-6; X -= mu; X /= sd
            w = {"ref": group_weights(d["subject"][train]), "norc": group_weights(d["subject"][train]),
                 "win": np.ones(int(train.sum())), "sess": group_weights(d["stream"][train])}[v]
            h = LogisticRegression(C=C, max_iter=500).fit(X[train], d["y"][train], sample_weight=w)
            p = proba(h, X[held]); del X
            assert np.array_equal(np.concatenate([u[2] for u in us]), d["y"][held])
            OUT.mkdir(parents=True, exist_ok=True); tmp = OUT / f"{v}.tmp.npz"; np.savez(tmp, p=p); os.replace(tmp, OUT / f"{v}.npz")
            print(f"done {v}: {time.time() - t0:.0f}s", flush=True)
        del F, logc
    P = {v: np.load(OUT / f"{v}.npz")["p"] for v in VARS}; z3 = np.load(D3 / f"{name}.npz")["p"]
    assert np.abs(P["ref"] - z3).max() < 1e-6, f"ref does not reproduce NB-104 delay3 (max diff {np.abs(P['ref'] - z3).max():.2e})"
    rows = []; off = 0
    for scope, unit, y, st, ctx, run, br in us:
        n = len(y); sl = slice(off, off + n); off += n
        for v in VARS:
            d3 = P[v][sl]; fused = apply(equalise(0.4 * d3 + 0.1 * br["ms"] + 0.5 * br["nets"], st, 1.0, 30, False), st, run, "sched", 1.0)
            rows.append(dict(unit=unit, variant=v, fusion=cell_mean(y, fused.argmax(1), st, ctx), alone=cell_mean(y, d3.argmax(1), st, ctx)))
    r = pd.DataFrame(rows); tmp = OUT.parent / "stage0b.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT.parent / "stage0b.csv")
    hit = []
    for col in ("fusion", "alone"):
        t = r.pivot(index="unit", columns="variant", values=col); print(f"\n== known, {col} =="); print(t.round(4).to_string())
        for v in VARS[1:]:
            dd = t[v] - t["ref"]; up = int((dd > 1e-12).sum())
            print(f"  {v:5s} vs ref {dd.mean():+.4f} (SE {dd.std(ddof=1) / 2:.4f}) up {up}/4")
            if col == "fusion" and dd.mean() >= 0.02 and up >= 3: hit.append(v)
    print(f"\nSTAGE 0b: {'-> stage 1 LOSO cost for ' + ', '.join(hit) if hit else 'delay3 invariance is NOT the known-cell cap; hypothesis closed'}")


if __name__ == "__main__":
    main()
