# NB-030 — analytic covariance shrinkage thesis

## Thesis

NB-026--028 established that keeping full, band-specific log-covariance
features generalizes well. Its only covariance regularization is a fixed
`1e-4` diagonal ridge, however. Per-window covariance estimates can remain
noisy after narrow-band filtering, particularly at higher frequencies.

Oracle Approximating Shrinkage (OAS) is an analytic, label-free estimator that
shrinks each current-window covariance toward its own scaled identity. It may
stabilize eigenvalues and log-covariance features while retaining every spatial
coordinate that the failed CSP projection discarded.

## Predeclared design

- Keep the exact seven frequency bands, window centering, upper-triangle
  log-covariance feature representation, feature standardization, linear head,
  optimizer, and 30-epoch budget from NB-026.
- Replace only covariance estimation: use analytic per-window OAS shrinkage
  plus the original `1e-4` numerical ridge before eigendecomposition.
- OAS uses no labels, learned hyperparameters, history, metadata, or future
  windows at inference. The classifier and standardizer are fit from public
  training windows only.
- Use fixed global seed `46`; do not tune a shrinkage coefficient against the
  public score.

## Falsification criterion

Compare the official cell-mean balanced accuracy with the predeclared
FilterBankLogCov three-seed reference of `0.4217688507`.

- At or below that reference: close OAS shrinkage and keep the original ridge
  covariance model.
- Above it: run one unchanged seed-47 replication before promotion.

## Command

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
$env:NEURALBENCH_EXTRACT_CPUS = "1"

benchopt run tracks/bci_decoding --config experiments/configs/training_nb030_oas_logcov.yml -s FilterBankOASLogCov
```

Artifacts are written to
`tracks/bci_decoding/outputs/FilterBankOASLogCov`. `training_state.pt` supports
safe resume; only the resulting `weights.pt` belongs in a future submission.

## Result

NB-030 completed with `balanced_accuracy_cell_mean = 0.4298543521` across 8
cells in `98.1846 s`. Session mean was `0.4298312797`, pooled balanced
accuracy was `0.4282331174`, and accuracy was `0.4278145695`.

This is `+0.0080855014` above the predeclared FilterBankLogCov three-seed
reference (`0.4217688507`), so it passes the promotion gate. Run one exact
replication under seed 47 before deciding whether OAS is a new candidate.
