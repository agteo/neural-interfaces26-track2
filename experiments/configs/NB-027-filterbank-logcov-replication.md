# NB-027 — filter-bank log-covariance seed-43 replication

## Question

Does NB-026's large public-contract improvement persist under an independent
global random seed?

## Fixed design

- Exact copy of NB-026's model, seven frequency bands, covariance/log feature
  construction, training-only standardization, AdamW budget, and static
  inference contract.
- Global Benchopt seed changes from `42` to `43`.
- A separate solver name and output folder prevent accidental reuse of
  NB-026's weights or full training-state checkpoint.
- No representation, optimization, preprocessing, or submission-contract
  change is permitted.

## Command

```powershell
benchopt run tracks/bci_decoding --config experiments/configs/training_nb027_seed43.yml -s FilterBankLogCovSeed43
```

## Promotion rule

Promote the family only if the independent result remains meaningfully above
NB-025 (`0.3508993403`). Then run one final seed before considering a
submission or bounded ensemble.

## Result

NB-027 completed with `balanced_accuracy_cell_mean = 0.4307397880` across 8
cells in `123.6081 s`. Session mean was `0.4298806162`, pooled balanced
accuracy was `0.4288685802`, and accuracy was `0.4278145695`.

This is `+0.0119178524` above NB-026 and `+0.0798404477` above the matched
NB-025 window-normalization control. The family passes its replication gate;
the next action is one final, unchanged seed before considering promotion.
