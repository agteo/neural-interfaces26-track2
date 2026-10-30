# Distillation retrospective — NB-007 through NB-012

## What the experiments establish

The public CTNet teacher is reliably stronger than EEGNet, but this did not
transfer to an EEGNet student in the current setup. The ordinary EEGNet
seed-33 reference scored `0.29919`. The online single-teacher pilot (NB-007),
no-KD control (NB-008), cached-logit variants (NB-009/010), and three-teacher
ensemble variants (NB-011/012) scored `0.29878`, `0.29472`, `0.29871`,
`0.28414`, `0.28369`, and `0.28499`, respectively.

This is enough evidence to stop tuning this exact objective. It is not enough
to conclude that all teacher--student methods are unsuitable for BCI decoding.

## Likely lessons

1. **The objective had limited new information.** All models trained on the
   same labeled public windows. A teacher can soften class boundaries, but it
   cannot supply extra examples, new labels, or the sealed session shift.
2. **Architecture compression is a difficult transfer.** CTNet's advantage may
   depend on its attention/spatial-temporal representation. Matching only
   logits, or one automatically selected penultimate activation, asks EEGNet
   to reproduce a function it may not have capacity to represent.
3. **The public test signal is small and noisy.** The teacher's mean advantage
   is real, but the student comparisons use one seed. Their consistently low
   scores are a clear stop signal for this branch, not a calibrated estimate
   of a tiny KD effect.
4. **Feature matching was engineering-valid but weakly specified.** NB-012
   aligned the inputs to each model's final learned layer through a learned
   projector. Those layers are not necessarily semantically corresponding
   CTNet/EEGNet representations, so an MSE penalty can constrain rather than
   help the student.
5. **Distillation does not speed this training loop by itself.** It adds
   teacher inference/cache work; its usual value is a smaller deployable model
   or transfer from a genuinely stronger/pretrained teacher, neither of which
   has been demonstrated here.

## Conditions for revisiting it

Revisit only after a new teacher has a material, replicated advantage or after
we can use additional *training-only* unlabeled EEG for representation
pretraining. Pre-register a capacity-matched student, an explicit intermediate
layer correspondence, and a seed-33/34/35 evaluation plan. Do not use rewards,
pseudo-label updates, or any state that crosses sessions at streamed
inference.
