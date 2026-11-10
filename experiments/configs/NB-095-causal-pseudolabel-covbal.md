# NB-095 — causal pseudo-label adaptation of the covbal head

Status: CLOSED 2026-11-11. Gates FAILED: W3_top50 LOSO +0.0077 (5/8; second half +0.022, 8/8), known -0.0063 (2/4). W10: LOSO +0.013 (second half +0.033, 8/8), known -0.012.

## Why (NB-095a / NB-095b feasibility, analysis only, 2026-11-10)

The NB-085 oracle per-cell bias leaves +0.031 LOSO / +0.040 known beyond NB-087, and NB-092 showed
label-free balancing cannot reach it. Two checks on saved outputs:

- NB-095a (`scripts/run_nb095a_pseudolabel_feasibility.py`). NB-087's top-30% confident
  predictions are 0.84 (LOSO) / 0.88 (known) correct vs 0.68 / 0.73 overall, but only 0.61-0.79 in
  the weak subjects (S2, S4, S9, P04). Class-centre adaptation on the 3 fused class probabilities
  fails even with true labels (LOSO -0.014): three probabilities are too little to adapt.
- NB-095b (`scripts/run_nb095b_covbal_adaptation_bound.py`, outputs `outputs/NB-095b`). Refit
  covbal's logistic head (6027 tangent features) on source + a stream's first half; score the second
  half. Reproduces the saved covbal exactly (correlation 1.0, all 12 units).

  | second half vs unadapted | LOSO | known |
  |---|---|---|
  | covbal alone, true labels, W3 | +0.164 (8/8) | +0.110 (4/4) |
  | covbal alone, pseudo-labels, W3 | +0.052 (7/8) | +0.038 (3/4) |
  | NB-087 fusion, true labels, W3 | +0.057 (8/8) | +0.041 (4/4) |
  | NB-087 fusion, pseudo-labels, W3 | +0.013 (6/8) | +0.020 (3/4) |

  W = session weight in units of one training subject; pseudo-labels = NB-087's predictions, top 50%
  by confidence. W3 beat W1.

## Method (NB-095, causal, CPU)

Per held stream, in acquisition order, state reset per stream: covbal from the current head; fusion
and prior equalisation exactly as NB-087; window t's pseudo-label (argmax of the unadapted NB-087
output) is kept if its confidence is at or above the running (1 - frac) quantile of the stream so
far; every K windows the head is refit (warm start) on source windows (subject-balanced weights) plus
the kept windows, each weighted W x subject weight / max(n_kept, 50). The head used at window t is
fitted on windows < t only.

- Primary (pre-declared): `W3_top50` (W 3, frac 0.5, K 10, ramp 50, NB-087 labels).
- Sensitivity (not promotable): `W10_top50`, `W3_top30`, `W3_top50_relabel` (labels from the adapted
  output itself).
- Checks: covbal from the initial head must match the saved covbal (max abs diff < 1e-4, asserted);
  the NB-087 reference is recomputed and asserted. Synthetic smoke test: W 0 reproduces NB-087 to
  2e-16; changing windows from t = 70 on leaves windows 0-69 bit-identical (causal).
- Scored on whole streams (official metric); second-half scores also printed for comparison with
  NB-095b. Whole-stream gains should be smaller (early windows have little adaptation).

## Pre-declared gate (paired per unit; pass if either holds)

- A: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
- B: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.

Reference: NB-087 configuration.

## Command (PowerShell, repo root)

```powershell
.venv\Scripts\python.exe scripts/run_nb095_causal_pseudolabel_covbal.py
```

CPU only (4 threads, GPU hidden), about 1.5 GB RAM peak, estimated 15-40 min. Resumable (one npz per
unit in `outputs/NB-095`, atomic); `--score-only` re-scores; `--only S1` runs one unit.

## If it passes (deployment notes)

`submission.py` would ship the source tangent features (2655 x 6027, about 64 MB float32) plus
labels and weights, the standardisation and the initial head, and refit with warm start every 10
windows inside `predict()` (about 0.5-1 s per refit). Check the package size limit and inference time
(NB-087 about 430 s) before building.
