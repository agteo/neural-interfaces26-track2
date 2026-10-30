# Distillation retrospective — NB-007 through NB-012

## Decision

Close the current CTNet-to-EEGNet distillation branch and return to CTNet as
the performance path. This is a decision about the tested formulation, not a
claim that all teacher--student learning is unsuitable for Track 2.

## Evidence

The public CTNet seed series is consistently stronger than the EEGNet series:
`0.35479 ± 0.00577` versus `0.31477 ± 0.03613` for streamed balanced accuracy.
That teacher advantage did not transfer to an EEGNet student on seed 33:

| Experiment | Student training approach | `test/bal_acc_stream_mean` |
|---|---|---:|
| NB-001 | ordinary EEGNet reference | 0.29919 |
| NB-007 | single CTNet, online logits, T=2, KD=0.5 | 0.29878 |
| NB-008 | same harness, no KD control | 0.29472 |
| NB-009 | cached single-teacher logits, T=2, KD=0.1 | 0.29871 |
| NB-010 | cached single-teacher logits, T=2, KD=0.2 | 0.28414 |
| NB-011 | cached three-CTNet ensemble logits, T=2, KD=0.05 | 0.28369 |
| NB-012 | NB-011 plus projected feature matching | 0.28499 |

None exceeded the ordinary EEGNet reference. NB-011 and NB-012 provide a
clear stop signal for progressively stronger teachers in this setup.

## What we learned about the approach

- **No new information entered the student.** Teacher and student trained on
  the same labeled public windows. Soft logits can smooth decision boundaries,
  but cannot add examples, labels, or knowledge of the sealed session shift.
- **The architecture gap probably matters.** CTNet's advantage may rely on
  spatial-temporal attention features that a compact EEGNet student cannot
  represent adequately from logit targets alone.
- **Feature matching needs a principled correspondence.** NB-012 projected
  automatically chosen penultimate activations. Equivalent layer positions do
  not guarantee equivalent EEG representations, so its MSE term may constrain
  the student instead of guiding it.
- **Distillation does not make this workflow faster by default.** It adds
  teacher forward passes or cache generation. Its payoff would be a smaller
  deployable student or a better generalizing representation, neither of which
  appeared here.
- **The public proxy remains a noisy development signal.** One seed cannot
  establish a subtle gain. The repeated failures are sufficient to close this
  branch, but not to precisely estimate every possible KD hyperparameter.

## When to revisit distillation

Revisit only with a new source of value, such as a materially stronger,
replicated teacher or additional training-only unlabeled EEG for representation
pretraining. Pre-register:

1. a capacity-matched student;
2. explicit intermediate-layer correspondence rather than automatic layer
   selection;
3. a seed-33/34/35 comparison against both CTNet and ordinary EEGNet; and
4. a streamed-inference design that uses neither the teacher nor labels at
   inference and resets all state between sessions.

Detailed run protocol remains in
`experiments/distillation-retrospective.md` and `experiments/configs/`.
