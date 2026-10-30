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
