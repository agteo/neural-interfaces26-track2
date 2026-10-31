# Experiment learnings

## What has worked

- CTNet improved the NeuralBench cross-subject proxy over EEGNet: three CTNet
  seeds averaged `0.35479` versus EEGNet's `0.31477`.
- A three-member CTNet ensemble reached `0.36700`; adding a fourth member and
  validation-score weighting both reduced that result.
- REVE was the strongest NeuralBench proxy family, with NB-018 at `0.39067`.
  Its seed variance was substantial, however, and uniform/validation-weighted
  three-member ensembles settled near `0.38551` rather than improving it.
- Under the actual public Benchopt stream contract, stateless channel-wise
  window normalization is a strong, simple baseline: NB-025 reached official
  cell-mean balanced accuracy `0.35090`.
- A fixed filter-bank log-covariance representation made the first substantial
  official-contract gain: NB-026 reached `0.41882` and the independent NB-027
  seed reached `0.43074` cell-mean balanced accuracy. The third unchanged
  seed, NB-028, reached `0.41574`. The three-seed mean is `0.42177` with
  sample standard deviation `0.00792`, `+0.07087` above NB-025.
- The supervised filter-bank CSP thesis did not transfer: NB-029 reached only
  `0.30880` cell-mean balanced accuracy, `-0.11297` below the FilterBankLogCov
  three-seed reference. Preserve full log-covariance features rather than
  projecting them into this small supervised CSP basis.
- Analytic per-window OAS covariance shrinkage is promising: NB-030 reached
  `0.42985`, `+0.00809` above the original three-seed reference. It changes
  only covariance estimation while retaining all log-covariance coordinates.
  NB-031 confirmed it at `0.43462`, and NB-032 reached `0.45245`. The OAS
  three-seed mean is `0.43898 ± 0.01191`, `+0.01721` over the original family;
  promote it as the new leading submission candidate.
- Fixed early/middle/late temporal covariance views failed: NB-033 reached
  `0.38825`, `-0.05073` below the full-window OAS mean. The shorter segments
  likely made covariance estimates noisier while expanding feature dimension;
  keep full-window covariance and close this branch.

## What did not work

- CTNet-to-EEGNet distillation (NB-007--012) did not beat ordinary EEGNet.
  Caching, lower KD weights, ensemble teachers, and feature losses did not
  change that conclusion.
- More CTNet ensemble members and validation-weighted CTNet logits did not
  improve the three-member ensemble.
- REVE checkpoint ensembling initially failed because the generic loader
  restored a backbone but not REVE's trained probe/LoRA wrapper. Full
  `BrainModule` restoration fixed that implementation issue; the valid
  ensemble still did not beat NB-018.
- A simple CTNet–REVE 50:50 probability fusion failed despite low prediction
  agreement. The validation oracle bound was high, but uncalibrated fusion is
  not a license for public-score tuning.
- NB-024 running within-session normalization scored `0.34018`, below the
  matched stateless NB-025 control (`0.35090`). Keep current-window
  normalization but close that running-statistic design.
- NB-029's one-vs-rest CSP projection removed too much useful information or
  was too unstable for this multiclass cross-subject setting. Its loss is large
  enough to close the branch without a second seed.

## Contract and engineering lessons

- NeuralBench's public split is a cross-subject research proxy; Benchopt's
  Track 2 cell-mean metric is the submission-facing validation path.
- `predict(X)` receives EEG only. Do not build subject/session dispatch,
  metadata-dependent models, or whole-recording test scalers.
- The Track 2 contract allows label-free causal adaptation only within a
  session, with a reset on every new session. It forbids future windows,
  labels, and state transfer across sessions.
- On Windows, use `TRACK2_DATA_DIR=C:\Users\alext\Documents\BCI\data` and
  `NEURALBENCH_EXTRACT_CPUS=1` for the Benchopt PROTEUS path. This avoids
  legacy long-path failures and cache-extraction races.
- Preserve weights, full local training state, exact configuration, package
  versions, and external-data disclosures for any candidate considered for
  sealed submission.

## Current decision

The OAS filter-bank log-covariance family is the leading official-contract
submission candidate. It is static, global, and submission-safe: no state,
metadata, or test-time fitting. Its three unchanged seeds consistently improve
on the original covariance estimator. Package NB-032, the strongest fully
reproducible single model, before considering a bounded ensemble.

The NB-027 single-model package was accepted by Codabench warm-up and reported
approximately `0.43` cell-mean balanced accuracy, consistent with the local
public validation. Treat that as an integration confirmation, not a signal for
additional warm-up score tuning.

The NB-032 OAS package was also submitted and reported approximately `0.45`,
consistent with its local `0.45245` public result. The active research branch
is one predeclared temporal multi-view OAS comparison (NB-033), not repeated
warm-up tuning or another unprincipled ensemble sweep.
