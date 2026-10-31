# NB-031 — OAS log-covariance seed-47 replication

## Question

Does NB-030's OAS covariance improvement persist under an independent global
seed?

## Fixed design

- Exact NB-030 model: seven bands, per-window analytic OAS shrinkage, the
  original `1e-4` numerical ridge, full upper-triangle log-covariance features,
  training-only standardization, and a linear head.
- Only the global Benchopt seed changes from `46` to `47`.
- A separate solver name and output folder prevent reuse of NB-030 weights or
  `training_state.pt`.
- No representation, preprocessing, optimizer, or inference-contract change is
  allowed.

## Command

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
$env:NEURALBENCH_EXTRACT_CPUS = "1"

benchopt run tracks/bci_decoding --config experiments/configs/training_nb031_oas_seed47.yml -s FilterBankOASLogCovSeed47
```

## Decision rule

Promote OAS only if the independent run remains meaningfully competitive with
the `0.4217688507` FilterBankLogCov three-seed reference. If it fails, retain
the already-submitted original estimator and treat the NB-030 improvement as
seed-sensitive.

## Result

NB-031 completed with `balanced_accuracy_cell_mean = 0.4346230573` across 8
cells in `146.8347 s`. Session mean was `0.4340735512`, pooled balanced
accuracy was `0.4322332449`, and accuracy was `0.4317880795`.

This is `+0.0128542066` above the original FilterBankLogCov reference. The
two OAS seeds average `0.4322387047`, so the effect is replicated. Run one
final unchanged seed before packaging a new submission candidate.
