# NB-016 — validation-weighted three-CTNet ensemble

## Question

Can validation-derived weighting improve the promoted NB-013 three-member
CTNet ensemble without using any public-test labels for member selection?

## Design

- Members: the fixed NB-004/005/006 CTNet checkpoints used by NB-013.
- Split: unchanged fixed public PROTEUS subject split.
- Weight selection: evaluate each frozen member once on the shared validation
  loader, take its `bal_acc_stream_mean`, then normalize the three validation
  scores to sum to one. The retained checkpoints do not contain callback-score
  metadata, so this is the reproducible validation-only source of weights.
- Inference: weighted average of pre-softmax logits, one streamed window at a
  time. No labels, teacher, or adaptive state at inference.
- Primary metric: `test/bal_acc_stream_mean`.

## Guardrail

The test score must not determine weights. NB-013 and NB-015 establish only
the baseline and the decision not to add seed 36 with equal weighting.

## Promotion rule

Promote only if the validation-weighted ensemble exceeds NB-013's fixed
unweighted result (`0.3669995368`). Otherwise retain NB-013 unchanged and
move to a separate architecture-diversity experiment rather than continue
weight tuning.

## Commands

```powershell
python scripts\run_nb016_validation_weighted_ensemble.py --preflight
python scripts\run_nb016_validation_weighted_ensemble.py --smoke
python scripts\run_nb016_validation_weighted_ensemble.py
```

Preflight validates checkpoints and the common split without data loading.
Smoke loads the models, evaluates the validation-only weighting signal, and
forwards one public-test window without calculating public-test metrics. The
final command evaluates the weighted ensemble exactly once.

The validation pass runs on deep-copied modules so its streamed metric state
cannot contaminate the final public-test metric.

## Result

The corrected run scored `0.3616651595`, below NB-013's unweighted `0.3669995368`.
Validation scores for seeds 33/34/35 were `0.432314`, `0.485327`, and
`0.443454`, yielding weights `0.317622`, `0.356571`, and `0.325807`.

An earlier `0.24111` result is invalid: validation streamed-metric state had
leaked into test aggregation. The corrected implementation validates deep
copies, preserving fresh test metrics. Close ensemble-weight tuning.
