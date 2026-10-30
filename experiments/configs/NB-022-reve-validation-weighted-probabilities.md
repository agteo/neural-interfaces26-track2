# NB-022 — validation-weighted REVE probability ensemble

## Question

Can a validation-fixed mixture of the three correctly restored REVE members
improve on the uniform-logit NB-020 result without using public-test outcomes
to choose the ensemble rule?

## Fixed design

- Members: hash-verified full Lightning checkpoints NB-017/018/019.
- Reconstruction: restore each full `BrainModule` after NeuralBench constructs
  REVE's downstream probe/LoRA wrapper.
- Selection signal: each member's standalone validation
  `bal_acc_stream_mean`, normalized to sum to one.
- Aggregation: weighted arithmetic mean of each member's softmax
  probabilities; the wrapper returns the corresponding log probabilities for
  NeuralBench's loss/metric interface.
- Data discipline: validation computes weights; the public test loader is used
  once, only after weights are fixed.
- Training: none.

## Commands

```powershell
python scripts\run_nb022_reve_validation_weighted_probabilities.py --preflight
python scripts\run_nb022_reve_validation_weighted_probabilities.py --smoke
python scripts\run_nb022_reve_validation_weighted_probabilities.py
```

`--preflight` verifies retained checkpoint identity and common split. `--smoke`
builds the validation-derived weights and evaluates one unscored test batch.
The final command performs the single public evaluation; it does not train.

## Promotion rule

Promote NB-022 only if it exceeds NB-018 (`0.3906663656`). If it does not,
keep NB-018 as the submission candidate and close the three-member REVE
ensemble branch. Do not tune weights further against public-test results.

## Result

NB-022 completed with `test/bal_acc_stream_mean = 0.3855048418`. The
validation scores were `0.536564`, `0.573073`, and `0.530627`, producing
weights `0.327120`, `0.349378`, and `0.323501` for NB-017/018/019. The result
is effectively identical to uniform-logit NB-020 (`0.3855055571`) and remains
below NB-018 (`0.3906663656`). The fixed promotion rule therefore closes this
three-member REVE ensemble branch; do not perform further public-test weight
tuning.
