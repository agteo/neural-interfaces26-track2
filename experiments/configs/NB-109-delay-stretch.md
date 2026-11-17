# NB-109 — causal per-session re-stretch of the order-3 delay branch

Status: CLOSED 2026-11-17, FAILED stop rule. Known branch alone vs delay3 +0.0003 (1/4; bar +0.01, 3/4). LOSO alone +0.0054 (7/8); member vs NB-103 +0.0056 (4/8) / +0.0103 (3/4); vs NB-104 swap3 +0.0017 / +0.0013.

## Why

Fable review (2026-11-16), rank 2. The delay branch (0.4 of the fusion) only re-centres each session.
After that it standardises with a fixed training mean and SD. The nets also adapt to each session's
scale (causal AdaBN), worth +0.035 to +0.045 on known sessions (NB-081 / NB-083), and NB-080 traced
P04's drift to feature scale. `direction.md` has listed a "stretch step" several times; no config ran
it. Fable's odds: about 12% to pass the gate, about 4% for a sealed gain of +0.02 or more.

## Branch (`scripts/run_nb109_delay_stretch.py`)

NB-104's order-3 delay branch unchanged: OAS 123 x 123 per band, matrix log, causal re-centring, LR
C 1e-3, subject-balanced weights. Then, per stream and per band, one scalar, using the current and
earlier windows only:

- `q_t = ||f_t||^2`, the squared norm of the band's tangent features;
- `s_t = (30 v0 + sum_{i<=t} q_i) / (30 + t)`, where `v0` is the mean `q` over the training rows;
- `f_t <- f_t * sqrt(v0 / s_t)`.

It is applied identically to training and held-out streams, before the standardiser. There are 7
scalars per session, not per-feature variances, which NB-088 showed over-adapt. The script checks the
stretch against an explicit loop and checks that a later window never changes an earlier one.

## Pre-declared

Reference: **NB-103** (submitted, sealed 0.752).

- **Primary:** `equalise(0.4 stretch3 + 0.1 ms + 0.5 nets)`, gamma 1, n0 30.
- **Stop rule** (run `--only known` first): the stretched branch alone vs the NB-104 delay3 branch
  alone on the 4 known units must gain at least +0.01 with at least 3/4 up. Otherwise NB-109 FAILS
  and is closed, with no variants.
- **Gate:** primary vs NB-103, A or B.
- **Fold-in:** primary vs NB-104 swap3 (`0.4 delay3 + 0.1 ms + 0.5 nets`) at least 0 on LOSO and on
  known, so the stretch adds something on top of the package candidate.
- **Confirmation:** a pass must repeat at C 3e-4 (`--C 3e-4`) before the stretch goes into the NB-104
  package (`run_nb104_final_fit.py --stretch`).

## Cost

CPU only, 4 threads. About 5 GB RAM peak on the known unit, as NB-104. About 5-8 min for the known
unit, about 15-25 min for all units. Uses the cached `feat_delay3.npy` and NB-104's outputs.

## Commands

Check free RAM (at least 6 GB).

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
# 1. stop-rule unit
.venv\Scripts\python.exe scripts/run_nb109_delay_stretch.py --only known
# 2. only if the STOP RULE line says CONTINUE: all folds, then gate, fold-in, decision
.venv\Scripts\python.exe scripts/run_nb109_delay_stretch.py
# 3. only if DECISION [main] says PASS: confirmation
.venv\Scripts\python.exe scripts/run_nb109_delay_stretch.py --C 3e-4
```

Outputs: `outputs/NB-109/<arm>/<unit>.npz` and `outputs/NB-109/results_<arm>.csv`. `--score-only`
rescores.
