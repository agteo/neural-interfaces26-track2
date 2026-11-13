# NB-102 — time-delay (augmented) covariance branch as a fusion member

Status: CLOSED 2026-11-13. FAILED (fusion LOSO +0.0054, 5/8; known +0.0091, 3/4). Branch alone beats covbal alone (0.581 vs 0.551 LOSO; 0.620 vs 0.565 known). delay_lag1 and delay_b5 not run.

## Why

The filter-bank covariance has no temporal structure inside a band. Stacking each band-limited window
with a delayed copy gives a covariance whose off-diagonal block holds lagged cross-channel coupling,
weighted by amplitude. It is the amplitude-weighted counterpart of NB-101. NB-101's phase-only branch
was informative alone (0.492 LOSO) but added nothing to the fusion (LOSO -0.0002, known +0.0051), so
NB-102 asks whether lagged *power* coupling does better.

## Features (`scripts/build_nb101_feature_cache.py --feature delay`)

Per window and band, with the cache's filtering (mean removal, rfft, 7 brick-wall masks, irfft):

1. `[x(t); x(t + lag)]`, 82 channels by `480 - lag` samples;
2. OAS-shrunk covariance with the cache estimator (`_oas_covariance`, ridge 1e-4), 82 x 82;
3. lag per band, a quarter period of the band centre at 120 Hz (minimum 1): 12, 5, 3, 2, 1, 1, 1.

The builder's covariance-reproduction check runs first, as for NB-101, and passed then.

## Branch (`scripts/run_nb102_delay_covariance.py`)

The covbal pipeline, unchanged (shared with NB-101): matrix log → `featurize` (causal per-session
re-centering on the source reference) → standardise on training windows →
`LogisticRegression(C=1e-3, max_iter=500)` with `group_weights(subject)`. Feature dimension
7 x 3403 = 23,821. Units and train / held masks as NB-095 / NB-101.

| Variant | Feature | Bands | Role |
|---|---|---|---|
| **`delay`** | lags 12, 5, 3, 2, 1, 1, 1 | all 7 | **PRIMARY** |
| `delay_lag1` | lag 1 everywhere | all 7 | sensitivity |
| `delay_b5` | lags as primary | 1-4 ... 20-30 Hz (5) | sensitivity |

## Scoring (pre-declared; the same as NB-101)

Reference NB-087 = `equalise(0.4 covbal + 0.1 ms + 0.5 nets)` (gamma 1, n0 30, raw).

1. Branch alone vs covbal alone. **Feasibility bar:** alone < 0.40 LOSO → report and stop the branch.
2. Error overlap vs NB-087.
3. **Primary (gate):** `delay`, `equalise(0.3 covbal + 0.1 new + 0.1 ms + 0.5 nets)`.
4. Sensitivity (not promotable): `0.2 covbal + 0.2 new`; the two other variants; the joint row
   `0.3 covbal + 0.05 NB-102 + 0.05 NB-101 (phase_re)`.

## Gate (paired per unit; pass if either holds)

- A: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
- B: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.

NB-101 and NB-102 are two related branches tested against one gate, so a pass is weak evidence and
goes to the user for a decision (confirmation: re-fit with a different C, and the joint row), not to
packaging.

## Cost (estimate; to be replaced with the measured S0 timing)

- Feature cache: CPU, about 1.5 GB RAM, a minute or two; `feat_delay.npz` about 0.5 GB on disk
  (same again for `delay_lag1`).
- Branch: CPU (4 threads, GPU hidden). **About 4.5 GB RAM peak**: 82 x 82 x 7 matrices as float64
  tensors (about 1 GB each for the matrices and their logs) plus 23,821-dimensional features
  (about 0.5 GB). Featurizing is several times slower than covbal's 41 x 41, and the head is 4x wider.
  **Measured 2026-11-13:** feature cache about 1-2 min (`feat_delay.npz` 0.5 GB). S0 took about
  12 min including loading and matrix logs (18:06 to 18:18 by file times). The other LOSO units reuse
  the loaded matrices; `known` reloads all splits. Estimate for the full run: about 1-1.5 h.

## Commands

Check free RAM first: at least 6 GB free for the branch.

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
# 1. feature cache (primary); the covariance check line must show r > 0.9999
.venv\Scripts\python.exe scripts/build_nb101_feature_cache.py --feature delay
# 2. timing run, one fold
.venv\Scripts\python.exe scripts/run_nb102_delay_covariance.py --only S0
# 3. all units (S0 is skipped), then the score and gate
.venv\Scripts\python.exe scripts/run_nb102_delay_covariance.py
```

Sensitivity, only after the primary result:

```powershell
.venv\Scripts\python.exe scripts/run_nb102_delay_covariance.py --variant delay_b5
.venv\Scripts\python.exe scripts/build_nb101_feature_cache.py --feature delay_lag1
.venv\Scripts\python.exe scripts/run_nb102_delay_covariance.py --variant delay_lag1
```

Outputs: `outputs/NB-101/feat_delay*.npz` (shared cache), `outputs/NB-102/<variant>/<unit>.npz`,
`outputs/NB-102/results_nb102.csv`; stdout gives the per-unit tables, deltas / SE / units up, the
feasibility line and the gate. `--score-only` rescores without fitting.
