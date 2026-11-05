# NB-042 — tangent-feature artifact guard (LOSO only)

Status: **completed (2026-11-05); not promoted**.

Result: base reproduced `0.540801`; `tangent_q99` scored `0.540393` (paired
`-0.000408`, 3/8 folds), failing adoption. Outlier BA rose 0.3356 to 0.3501,
but only 25/1900 predictions changed. Close this clipping formulation.

## Hypothesis

NB-041 found that source-q99 covariance outlier windows score 34.5% accuracy,
versus 52.0% for other windows. NB-040 only protected later reference updates;
it could not repair the current outlier's feature. NB-042 tests whether clipping
the current tangent-space feature itself improves generalization.

## Fixed protocol

Use the NB-036 cache, eight LOSO folds, OAS covariances, all seven bands,
causal affine-invariant re-centering with `n0=30`, and LR `C=1e-3`. No
`test_*` cache array may be read. The base must reproduce `0.5408` within
`0.002`.

For each fold, replay source sessions using the unchanged causal reference.
For each band, set `s_b` to the source 99th percentile of
`||log(W_t C_t W_t)||_F / sqrt(41)`, where `W_t` is the current causal
whitening matrix. At every training and held-out window, replace tangent matrix
`T_t` with `min(1, s_b / ||T_t||_F * sqrt(41)) * T_t` before upper-triangle
vectorization. The reference update remains unmodified and causal.

| Variant | Feature | Role |
|---|---|---|
| `base` | Unchanged NB-036 tangent feature | Control |
| `tangent_q99` | Source-q99 clipped tangent feature | **Primary** |

## Decision rule

Adopt only if the primary gains at least `+0.010` paired LOSO cell-mean BA,
improves at least 6/8 folds, has paired SE at most `0.010`, and reduces
non-outlier OOF cell-mean BA by no more than `0.005`. Otherwise retain NB-037
and close this clipping formulation. A stream replay occurs only after this
LOSO decision is frozen.

The runner writes `oof_<variant>.csv` beside its result CSV so the non-outlier
check can be joined to NB-041's fixed q99 labels by `original_row`.

## Command

```powershell
.venv\Scripts\python.exe scripts\run_nb042_tangent_feature_guard_cv.py
```
