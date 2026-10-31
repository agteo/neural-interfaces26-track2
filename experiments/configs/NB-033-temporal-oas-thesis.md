# NB-033 — temporal multi-view OAS log-covariance thesis

## Thesis

OAS log-covariance features are now stable across three seeds, but a single
covariance over the entire four-second epoch can average away temporal command
dynamics. The cue-locked response may differ early, middle, and late in the
window. Fixed temporal views should expose those dynamics while retaining the
full-window representation already known to work.

## Predeclared design

- Keep the full NB-030 OAS log-covariance representation unchanged.
- Add three non-overlapping, fixed temporal views: samples `[0, 160)`,
  `[160, 320)`, and `[320, 480)`, corresponding to the early, middle, and late
  thirds of the 4-second input window.
- Each view applies its own current-window centering, the same seven fixed
  bands, analytic OAS covariance shrinkage, and full upper-triangle
  log-covariance features.
- Concatenate the full-window and three temporal-view feature vectors; fit only
  feature standardization and a linear head on public training windows.
- No labels, metadata, state, history, adaptation, future windows, downloads,
  or writes are used during inference.
- Use fixed seed `49`. This is one representation test, not a temporal-boundary
  or regularization search.

## Falsification criterion

Compare with the OAS three-seed mean of `0.4389772394`.

- At or below that mean: close temporal multi-view covariance and retain OAS.
- Above it: run one exact seed-50 replication before considering promotion.

## Command

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
$env:NEURALBENCH_EXTRACT_CPUS = "1"

benchopt run tracks/bci_decoding --config experiments/configs/training_nb033_temporal_oas.yml -s TemporalOASLogCov
```

Artifacts are written to `tracks/bci_decoding/outputs/TemporalOASLogCov`.
`training_state.pt` supports resume; `weights.pt` is the only later inference
artifact.

## Result

NB-033 completed with `balanced_accuracy_cell_mean = 0.3882476478` across 8
cells in `142.5490 s`. Session mean was `0.3882101788`, pooled balanced
accuracy was `0.3871534131`, and accuracy was `0.3854304636`.

This is `-0.0507295915` below the predeclared OAS three-seed mean
(`0.4389772394`). The temporal-view expansion does not pass its gate; do not
run seed 50. Retain full-window OAS as the leading representation.
