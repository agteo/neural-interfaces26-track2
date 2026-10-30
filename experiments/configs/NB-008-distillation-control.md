# NB-008 — cached-distillation harness control, seed 33

## Question

Does the standalone distillation harness reproduce an ordinary EEGNet result
when the KD loss weight is zero?

## Fixed design

- Dataset, split, preprocessing, student, seed, and evaluation: NB-007
- Student: EEGNet, seed 33
- Teacher: not evaluated during student optimization (`KD weight = 0.0`)
- Temperature: `2.0` (inactive)
- Primary metric: `test/bal_acc_stream_mean`
- Checkpoint policy: selected `best.ckpt` plus full-state `last.ckpt`

## Command

```powershell
python scripts\run_nb008_distillation_control.py
```

## Decision rule

This is a harness control, not a performance candidate. Compare it with NB-001
before interpreting NB-009. If it materially diverges, repair the harness
before changing KD parameters.

## Outcome

- Status: completed
- Student checkpoint: `C:\Users\alext\Documents\BCI\r\NB008\...\best.ckpt`
  (SHA-256 `49E2792B2417F87F8703F69B5F89E01E2968DD9BB576963756DA60B33B60EB91`)
- Resume checkpoint: epoch 11 / step 264
- `test/bal_acc_stream_mean`: `0.2947156727`

The control is `0.00447` below NB-001's ordinary EEGNet result. Treat NB-009
against this control first; do not equate an improvement over NB-008 with an
improvement over the original NeuralBench EEGNet baseline.
