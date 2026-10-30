# NB-016 — validation-weighted three-CTNet ensemble

## Question

Can validation-derived weighting improve the promoted NB-013 three-member
CTNet ensemble without using any public-test labels for member selection?

## Design

- Members: the fixed NB-004/005/006 CTNet checkpoints used by NB-013.
- Split: unchanged fixed public PROTEUS subject split.
- Weight selection: extract each selected checkpoint's recorded
  `val/bal_acc_stream_mean` from its training checkpoint metadata, then
  normalize those three validation scores to sum to one.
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
