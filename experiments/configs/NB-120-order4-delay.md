# NB-120 — order-4 delay embedding (164 x 164)

Status: CLOSED 2026-11-17, FAILED. swap4 vs NB-110 LOSO -0.0006 (6/8), known -0.0001 (3/4); delay4 alone vs delay3 +0.0034 / +0.0016; on NB-116b -0.0055 / -0.0055. Ran automatically at 17:39 when RAM freed.

## Why

Order 2 -> 3 (NB-103 -> NB-104) gave LOSO +0.004 and known +0.009. NB-120 tests whether the trend
continues to order 4: `[x(t); x(t + lag); x(t + 2 lag); x(t + 3 lag)]`, same lags per band (12, 5, 3, 2,
1, 1, 1), OAS 164 x 164. The decision layer is exhausted (NB-112 to NB-119); this is the one remaining
change to the signal representation with a measured upward trend. Expected at best about +0.003.

## Build

1. `build_nb101_feature_cache.py --feature delay4` -> `outputs/NB-101/feat_delay4.npy` (2.0 GB) + meta.
   About 3 GB RAM, about 10-15 min. The builder's covariance self-check runs first.
2. `run_nb120_order4_delay.py`: NB-104's branch on the order-4 cache, memory-light (memory-mapped cache,
   logs per band). About 5.5-6 GB RAM, about 35-50 min.

## Pre-declared

Reference: NB-110 (NB-104 swap3).

- **Primary:** `equalise(0.4 delay4 + 0.1 ms + 0.5 nets)`.
- **Gate:** A or B vs NB-110 -> candidate, user decision.
- **Non-inferior** (NB-104's selection rule): LOSO >= +0.005 and known >= 0 vs NB-110 -> may replace
  delay3 in the packages, user decision.
- **Sensitivity:** delay4 alone vs delay3 alone; the NB-116b stack with delay4 (same T) vs NB-116b.
- A replacement package needs a re-fit (`run_nb104_final_fit.py` adapted to order 4) and a timing
  check: the delay branch's eigendecompositions grow about 2.4x.

## Commands

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
.venv\Scripts\python.exe scripts/build_nb101_feature_cache.py --feature delay4
.venv\Scripts\python.exe scripts/run_nb120_order4_delay.py
```

Outputs: `outputs/NB-120/delay4/<unit>.npz`, `outputs/NB-120/results_nb120.csv`.
