# NB-009 — cached-logit CTNet-to-EEGNet distillation, seed 33

## Question

Can a conservative cached-logit KD loss improve EEGNet without repeated CTNet
forward passes during every training epoch?

## Fixed design

- Dataset, split, preprocessing, student, seed, and evaluation: NB-007
- Teacher: frozen NB-004 CTNet seed-33 checkpoint
- Student: EEGNet, seed 33
- Teacher logits: generated once for training windows only and held in memory
- Temperature: `2.0`
- KD weight: `0.1`
- Primary metric: `test/bal_acc_stream_mean`
- Checkpoint policy: selected `best.ckpt` plus full-state `last.ckpt`

## Command

```powershell
python scripts\run_nb009_cached_distillation.py
```

## Decision rule

Interpret NB-009 only against the NB-008 control. Promote one additional
parameter screen only if it exceeds both the matched ordinary EEGNet result and
the no-KD harness control. Do not run seeds 34/35 until a seed-33 setting
clears that gate.

## Outcome

- Status: completed
- Student checkpoint: `C:\Users\alext\Documents\BCI\r\NB009\...\best.ckpt`
  (SHA-256 `8D92D038A300FFAA2E9AE342C2E0E836051C55613FDBA3826A4C02BF70E12C5C`)
- Resume checkpoint: epoch 12 / step 288
- `test/bal_acc_stream_mean`: `0.2987092733`

Cached low-KD improves the NB-008 control by `0.00399`, but remains `0.00048`
below ordinary NB-001 EEGNet. It does not clear the promotion gate for seeds
34/35. At most one additional, weight-only cached KD screen is justified before
returning to the CTNet baseline.
