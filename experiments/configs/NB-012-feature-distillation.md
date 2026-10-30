# NB-012 — ensemble feature distillation, seed 33

## Fixed design

- Student, teachers, cached logits, data, seed, and evaluation: NB-011
- Logit KD: temperature `2.0`, KD weight `0.05`
- Feature loss: `0.1` times MSE between L2-normalized penultimate features
- Student feature: input to EEGNet's final learned layer
- Teacher feature: mean input to each CTNet teacher's final learned layer,
  projected to the teacher feature width by a learned student projection

## Command

```powershell
python scripts\run_nb012_feature_distillation.py
```

## Gate

Run this only after NB-011 is recorded. It tests feature supervision as the
single added ingredient; do not run seeds 34/35 unless a setting beats ordinary
NB-001 EEGNet at seed 33.
