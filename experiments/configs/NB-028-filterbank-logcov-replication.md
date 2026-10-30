# NB-028 — filter-bank log-covariance seed-44 replication

## Question

Does the NB-026/NB-027 improvement remain stable under a third independent
global seed?

## Fixed design

- Exact copy of NB-026 and NB-027: seven frequency bands, log-covariance
  features, training-only feature standardization, AdamW budget, and static
  inference.
- Global Benchopt seed changes from `43` to `44` only.
- A separate solver name and output folder prevent reuse of model weights or
  full training-state checkpoints from the first two runs.
- No preprocessing, optimizer, representation, or inference-contract tuning is
  allowed.

## Command

```powershell
benchopt run tracks/bci_decoding --config experiments/configs/training_nb028_seed44.yml -s FilterBankLogCovSeed44
```

## Decision rule

Record all three seed results and use their mean and spread to decide whether
the static filter-bank model is a sound submission candidate. Do not select or
tune based on a single seed or the public leaderboard.

## Result

NB-028 completed with `balanced_accuracy_cell_mean = 0.4157448284` across 8
cells in `118.6517 s`. Session mean was `0.4151050695`, pooled balanced
accuracy was `0.4146081890`, and accuracy was `0.4132450331`.

The three unchanged seeds (42, 43, 44) have cell-mean balanced accuracies of
`0.4188219356`, `0.4307397880`, and `0.4157448284`: mean `0.4217688507` and
sample standard deviation `0.0079199391`. All three exceed NB-025's matched
window-normalization baseline (`0.3508993403`), so the static global model is
promoted as the submission candidate.
