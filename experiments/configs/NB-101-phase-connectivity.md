# NB-101 — phase-connectivity branch as a fusion member

Status: CLOSED 2026-11-13. FAILED (fusion LOSO -0.0002, 4/8; known +0.0051, 2/4). Branch alone 0.492 LOSO vs covbal 0.551 (feasibility cleared). phase_reim sensitivity not run.

## Why

Every member of the NB-087 fusion learns band power (filter-bank covariance, Shallow-style and
filter-bank nets). The blend is saturated on those inputs (NB-088 to NB-100 each moved it by about
+-0.01). Phase coupling with amplitude removed is a different signal; mental subtraction and word
association are plausibly network tasks. NB-102 (time-delay covariance) is the amplitude-weighted
counterpart, so the pair separates "phase alone" from "lagged power".

## Features (`scripts/build_nb101_feature_cache.py`)

Per window and band, with filtering identical to the OAS cache (mean removal, rfft, the 7 brick-wall
masks 1-4, 4-8, 8-13, 13-20, 20-30, 30-45, 45-70 Hz):

1. analytic signal by FFT Hilbert transform of the band-limited spectrum; drop 30 samples (0.25 s)
   at each end;
2. unit phasors `u = z / |z|`; complex phase-locking matrix `P = mean_t u_t u_t^H` (41 x 41);
3. **primary `phase_re`:** `(1 - a) Re P + a I`, `a = 0.05`, all 7 bands → `(N, 7, 41, 41)`;
4. sensitivity `phase_reim`: `[[Re P, -Im P], [Im P, Re P]]`, same shrinkage → `(N, 7, 82, 82)`
   (adds lagged / imaginary coupling).

Built-in checks: the plain OAS covariance recomputed from the raw cache must reproduce
`NB-036/oas_cov_run.npz` with r > 0.9999 overall and per band, or the script stops; the Hilbert
real part equals the band-limited signal; `diag P = 1`; features symmetric and SPD.

The same script builds NB-102's `delay` / `delay_lag1` features later (shared cache).

## Branch (`scripts/run_nb101_phase_connectivity.py`)

The covbal pipeline, unchanged: matrix log → `featurize` (causal per-session re-centering on the source
reference, `run_nb040` `session_features`) → standardise on training windows →
`LogisticRegression(C=1e-3, max_iter=500)` with `group_weights(subject)`. Train / held masks per unit
as in `run_nb095` (8 LOSO folds; P04/P10 later sessions trained on all other windows). Feature
dimension 7 x 861 = 6027 (as covbal). Window order is asserted against `units()`.

## Scoring (pre-declared)

Reference NB-087 = `equalise(0.4 covbal + 0.1 ms + 0.5 nets)` (gamma 1, n0 30, raw).

1. Branch alone vs covbal alone. **Feasibility bar:** alone < 0.40 LOSO → report and stop the branch
   (fusion rows still printed).
2. Error overlap vs NB-087: right where NB-087 is wrong / wrong where it is right.
3. **Primary (gate):** `phase_re`, `equalise(0.3 covbal + 0.1 new + 0.1 ms + 0.5 nets)`.
4. Sensitivity (not promotable): `0.2 covbal + 0.2 new`; `phase_reim` in both fusions; once NB-102
   exists, `0.3 covbal + 0.05 NB-101 + 0.05 NB-102`.

## Gate (paired per unit; pass if either holds)

- A: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
- B: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.

Two related branches (NB-101, NB-102) are tested against one gate, so a single pass is weak evidence.
A pass goes to the user for a decision (confirmation: the other branch added, and a re-fit with a
different C), not to packaging.

## Cost (to be replaced with the measured S0 timing)

- Feature cache: CPU, about 1 GB RAM, minutes; `feat_phase_re.npz` about 130 MB.
- Branch: CPU (4 threads, GPU hidden), 9 units, about 1 GB RAM for `phase_re`. Each unit featurizes
  all 2,655 (known) or 1,900 (LOSO) windows and fits a 6027-dimensional head, as covbal does.
  **Measured 2026-11-13:** feature cache about 30 s or less; S0 about 30 s including loading and
  matrix logs; later LOSO units about 11 s each. The whole branch takes about 2 minutes.
- Sensitivity `phase_reim`: 82 x 82 matrices, about 0.5 GB on disk, 3.5-4 GB RAM peak, several times
  slower. Run only after the primary.

## Commands

Check free RAM first (about 1 GB needed for the primary).

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
# 1. feature cache (primary); first line printed must be the covariance check with r > 0.9999
.venv\Scripts\python.exe scripts/build_nb101_feature_cache.py
# 2. timing run, one fold
.venv\Scripts\python.exe scripts/run_nb101_phase_connectivity.py --only S0
# 3. all units (S0 is skipped), then the score and gate
.venv\Scripts\python.exe scripts/run_nb101_phase_connectivity.py
```

Sensitivity, only after the primary (3.5-4 GB RAM):

```powershell
.venv\Scripts\python.exe scripts/build_nb101_feature_cache.py --feature phase_reim
.venv\Scripts\python.exe scripts/run_nb101_phase_connectivity.py --feature phase_reim
```

Outputs: `outputs/NB-101/feat_*.npz`, `outputs/NB-101/<feature>/<unit>.npz`,
`outputs/NB-101/results_nb101.csv`; stdout gives the per-unit tables, deltas / SE / units up, the
feasibility line and the gate. `--score-only` rescores without fitting.
