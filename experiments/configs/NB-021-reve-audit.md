# NB-021 — validation-only REVE ensemble audit

## Purpose

Diagnose why NB-020 raw-logit averaging collapsed to chance despite three
strong individual REVE checkpoints, without accessing public-test labels or
running another public-test ensemble.

## Design

- Data scope: shared validation loader only; the test loader is never opened.
- Members: frozen, hash-verified NB-017/018/019 REVE checkpoints.
- Checks: standalone validation balanced accuracy, predicted-class distribution,
  mean logit spread, mean softmax confidence, validation target-order equality,
  and pairwise prediction agreement.
- Execution: sequential GPU inference, no optimizer, gradient, checkpoint
  mutation, or training.

## Commands

```powershell
python scripts\run_nb021_reve_audit.py --preflight
python scripts\run_nb021_reve_audit.py
```

## Decision rule

If the models retain meaningful validation accuracy, have consistent target
ordering, and show different logit scales, prepare one validation-calibrated
probability ensemble. If the audit instead finds collapsed predictions or a
loading/mapping inconsistency, repair that issue before any ensemble result is
interpreted.

## Initial run status

The first audit is invalid because it used the incomplete REVE reconstruction
also used by the initial NB-020 run. The corrected audit restores the full
saved Lightning module (including trained probe/LoRA head) after wrapper
construction.

## Corrected audit result

The full-state restoration rerun is valid. Validation balanced accuracy was
`0.536287`, `0.573262`, and `0.530913` for NB-017/018/019. Pairwise prediction
agreement was `0.738786`, `0.707124`, and `0.625330`, so the models are both
non-collapsed and meaningfully diverse. Rerun the invalidated NB-020 baseline
with the corrected loader before adding calibration.
