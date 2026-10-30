# NB-011 — three-CTNet ensemble-logit distillation, seed 33

## Fixed design

- Student, data, seed, and evaluation: NB-009
- Teachers: frozen CTNet checkpoints from NB-004, NB-005, and NB-006
- Teacher targets: arithmetic mean of the three cached training-window logits
- Temperature: `2.0`; KD weight: `0.05`
- Feature loss: none

## Command

```powershell
python scripts\run_nb011_ensemble_distillation.py
```

## Gate

NB-011 isolates a stronger, smoother teacher. Compare it with NB-001 and
NB-008. Run NB-012 only after recording this result.
