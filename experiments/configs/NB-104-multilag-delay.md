# NB-104 — order-3 (multi-lag) delay-embedded covariance in place of covbal

Status: CLOSED 2026-11-14. Gate B PASSED vs NB-087 (LOSO +0.0105, 6/8; known +0.0315, 4/4); selection vs NB-103 NOT met (LOSO +0.0039 < +0.005, 4/8; known +0.0090). NB-103 stays the candidate.

## Why

The only lever since NB-087 that moved a branch was lagged coupling: NB-102's order-2 delay covariance
(`[x(t); x(t + tau)]`, one lag per band) beats covbal alone by +0.029 LOSO / +0.055 known, and swapped in
for covbal (NB-103) passes gate B (+0.0066 / +0.0225, confirmed at C 3e-4). One lag per band samples the
temporal structure thinly. NB-104 uses the standard augmented-covariance form, an order-3 embedding.

## Feature (`scripts/build_nb101_feature_cache.py --feature delay3`)

Per window and band, with the cache's filtering: `[x(t); x(t + tau); x(t + 2 tau)]`, 123 channels by
`480 - 2 tau` samples, OAS covariance (cache estimator, ridge 1e-4), 123 x 123. `tau` as NB-102: 12, 5,
3, 2, 1, 1, 1 samples. It holds the lag-tau and lag-2tau blocks and the cross term in one SPD matrix.
Saved as `outputs/NB-101/feat_delay3.npy` (1.1 GB, memory-mappable) + `feat_delay3_meta.npz`. The
builder's covariance-reproduction, symmetry and SPD checks run as before; its order-2 code path is
unchanged (same slices), so `delay` / `delay_lag1` would rebuild identically.

## Branch (`scripts/run_nb104_multilag_delay.py`)

The covbal pipeline unchanged, run one band at a time to bound memory (identical result; featurize is
per band): matrix log → causal per-session re-centering on the source reference → standardise →
`LogisticRegression(C=1e-3, max_iter=500)` with `group_weights(subject)`. 7 x 7,626 = 53,382 dims.

## Pre-declared

| Variant | Fusion (then equalisation, gamma 1, n0 30, raw) | Role |
|---|---|---|
| NB-087 | `0.4 covbal + 0.1 ms + 0.5 nets` | gate reference |
| NB-103 swap | `0.4 delay + 0.1 ms + 0.5 nets` | selection reference |
| **`swap3 (primary)`** | `0.4 delay3 + 0.1 ms + 0.5 nets` | **PRIMARY** |
| `swap 0.2 delay + 0.2 delay3` | both delay branches | sensitivity |

Also printed: delay3 alone vs NB-102 delay alone and covbal alone; error overlap vs NB-087.

**Gate** (paired per unit vs NB-087; pass if either): A LOSO >= +0.02 with >= 5/8 up and known >= -0.01;
B LOSO >= -0.01 and known >= +0.02 with >= 3/4 up.

**Selection rule:** NB-104 replaces NB-103 as the package candidate only if the primary passes the gate
**and** its paired mean vs the NB-103 swap is >= +0.005 LOSO and >= 0 known. Otherwise NB-103 stays the
candidate. Either way the packaging decision is the user's.

## Cost

- Feature cache: CPU, about 2 GB RAM, a few minutes; 1.1 GB on disk.
- Branch: CPU (4 threads, GPU hidden). **About 5 GB RAM peak** (known unit): features 1.1 GB and their
  logs 1.1 GB (float32), tangent features 1.1 GB, one band in float64 0.6 GB, the head's training copy
  0.8 GB. Eigen-decompositions at 123 x 123 are about 3.4x NB-102's 82 x 82 and the head is 2.2x wider.
  **Measured 2026-11-14 (S0):** matrix logs 11 s, features 95 s, fit 7 s (36 iterations). The full
  run takes about 15-20 min, far below the 3-4 h estimate.

## Commands

Check free RAM first: at least 7 GB free for the branch.

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
# 1. feature cache; the covariance check line must show r > 0.9999
.venv\Scripts\python.exe scripts/build_nb101_feature_cache.py --feature delay3
# 2. timing run, one fold
.venv\Scripts\python.exe scripts/run_nb104_multilag_delay.py --only S0
# 3. all units (S0 is skipped), then the score, gate, selection and decision
.venv\Scripts\python.exe scripts/run_nb104_multilag_delay.py
```

Outputs: `outputs/NB-104/delay3/<unit>.npz`, `outputs/NB-104/results_nb104.csv`; stdout ends with the
gate lines, the selection line and the DECISION line. `--score-only` rescores without fitting.
