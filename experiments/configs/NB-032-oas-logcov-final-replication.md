# NB-032 — OAS log-covariance seed-48 final replication

## Question

Does the OAS covariance improvement remain stable for a third independent
global seed before it is considered for another submission package?

## Fixed design

- Exact NB-030/NB-031 model: seven frequency bands, per-window analytic OAS
  covariance shrinkage, original numerical ridge, full log-covariance features,
  training-only standardization, and a linear classifier.
- Only the Benchopt seed changes from `47` to `48`.
- A distinct solver/output name prevents checkpoint or training-state reuse.
- No hyperparameter, preprocessing, representation, or inference-contract
  change is permitted.

## Command

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
$env:NEURALBENCH_EXTRACT_CPUS = "1"

benchopt run tracks/bci_decoding --config experiments/configs/training_nb032_oas_seed48.yml -s FilterBankOASLogCovSeed48
```

## Decision rule

If the third seed remains competitive with the original `0.4217688507`
three-seed reference, record the OAS three-seed mean and package its strongest
single seed for a new submission. Otherwise keep the existing NB-027 package
as the preferred submission candidate.

## Result

NB-032 completed with `balanced_accuracy_cell_mean = 0.4524543088` across 8
cells in `123.3374 s`. Session mean was `0.4522587150`, pooled balanced
accuracy was `0.4506212577`, and accuracy was `0.4503311258`.

The OAS seed series is `0.4298543521`, `0.4346230573`, and `0.4524543088`:
mean `0.4389772394`, sample standard deviation `0.0119125433`. Every seed
exceeds the original FilterBankLogCov three-seed reference (`0.4217688507`),
and the OAS mean is `+0.0172083887` higher. Promote OAS and package NB-032,
the strongest individual seed, for the next submission.
