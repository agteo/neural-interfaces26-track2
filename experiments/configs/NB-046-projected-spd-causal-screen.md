# NB-046 — compact projected-SPD causal model (LOSO screen)

Status: **completed (2026-11-05); not promoted**.

Result: projected causal LOSO was 0.4938 versus the 0.5408 base (`-0.0470`).
The learned 41-to-10 projection discarded useful spatial information; close
this fixed-capacity projection screen.

## Hypothesis

The fixed 41-channel covariance representation transfers well after causal
re-centering but is limited by a linear head. A small learned spatial projection
can retain discriminative covariance structure while removing subject-specific
directions. Causal per-session SPD normalization then aligns the projected
features without identity metadata at inference.

## Frozen model

- Input: seven cached OAS covariances from NB-036, development windows only.
- Per band: a learned 41-to-10 orthonormal spatial projection.
- Representation: projected covariance, causal affine-invariant whitening by a
  running log-domain reference (`n0=30`), log map, scaled upper triangle.
- Head: linear three-class classifier.
- Training: 80 full-batch AdamW epochs, learning rate `3e-3`, weight decay
  `1e-3`, seed 46; subject-balanced cross-entropy so each source participant
  has equal total loss weight.
- Evaluation: the established eight leave-one-subject-out folds, official
  cell-mean balanced accuracy. No `test_*` cache array may be loaded.

The training reference is computed from source windows only. Each source and
held-out session begins at that reference and consumes only current/past
covariances in acquisition order. The deployable model must reset this state at
each session boundary.

## Outputs and promotion

Write `results_nb046.csv` with fold scores and `oof_projected_causal.csv` with
predictions/probabilities. Compare to the fixed NB-036 score of 0.5408.

Promote to the P10 chronological guard only if the projected causal model gains
at least `+0.020`, improves 6/8 folds, and has paired SE at most `0.015`.
Otherwise retain NB-045 and close this fixed-capacity projected-SPD screen.

## Command

```powershell
.venv\Scripts\python.exe scripts\run_nb046_projected_spd_causal_cv.py
```
