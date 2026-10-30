# NB-010 — cached-logit CTNet-to-EEGNet distillation, weight 0.2

## Question

Does increasing KD weight from `0.1` to `0.2` improve the cached-logit
distillation student at seed 33?

## Fixed design

- Dataset, split, preprocessing, student, seed, and evaluation: NB-009
- Teacher: frozen NB-004 CTNet seed-33 checkpoint
- Teacher logits: generated once for training windows only and held in memory
- Temperature: `2.0`
- KD weight: `0.2`
- Primary metric: `test/bal_acc_stream_mean`
- Checkpoint policy: selected `best.ckpt` plus full-state `last.ckpt`
- Difference from NB-009: KD weight only

## Command

```powershell
python scripts\run_nb010_cached_distillation.py
```

## Decision rule

Promote to one confirmation screen only if NB-010 exceeds both NB-008's
no-KD control and ordinary NB-001 EEGNet. Otherwise stop this KD-weight branch
and return to the CTNet baseline or a different hypothesis.

## Outcome

- Status: completed
- Student checkpoint: `C:\Users\alext\Documents\BCI\r\NB010\...\best.ckpt`
  (SHA-256 `8956ADD4D4B9F7A8924AD0A9A2C628A69CDAFF52EBD28EB9FBB1FD6202165CFF`)
- Resume checkpoint: epoch 15 / step 360
- `test/bal_acc_stream_mean`: `0.2841384411`

This is below both NB-008 (`0.29472`) and NB-009 (`0.29871`). Stop the
KD-weight branch; no seeds 34/35 and no further temperature screen are justified.
