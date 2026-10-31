# NB-029 — supervised filter-bank CSP thesis

## Thesis

The validated FilterBankLogCov model keeps every log-covariance coordinate and
asks a linear classifier to discover discriminative spatial patterns. Motor
imagery and related mental-command EEG often differ most in band-specific
spatial variance. A supervised common-spatial-pattern (CSP) projection should
therefore improve signal-to-noise by learning a small, class-discriminative
spatial basis from public labelled training windows before fitting the same
kind of linear decision rule.

## Predeclared design

- Keep NB-026's fixed seven bands: 1–4, 4–8, 8–13, 13–20, 20–30, 30–45, and
  45–70 Hz.
- For each band and class, learn a one-vs-rest CSP basis from trace-normalized
  *public training* covariances only.
- Keep exactly two CSP filters per class: one low- and one high-eigenvalue
  axis. This produces `7 × 3 × 2 = 42` log-normalized variance features.
- Fit feature standardization and a linear softmax head on public training
  windows only. Use the same AdamW budget as NB-026.
- At inference, use only the current EEG window plus fixed saved filters,
  standardizer, and classifier. No metadata, state, adaptation, labels, or
  test-set fitted statistic is used.
- Use the fixed global seed `45`. This is a representation comparison, not a
  public-leaderboard tuning loop.

## Falsification criterion

The official metric is cell-mean balanced accuracy. The current three-seed
FilterBankLogCov reference is `0.4217688507` (sample SD `0.0079199391`).

- If NB-029 is at or below `0.42177`, close the CSP branch and retain the
  simpler FilterBankLogCov submission candidate.
- If it clears `0.42177`, run one exact CSP replication under seed `46` before
  considering it a promotion candidate.

## Command

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
$env:NEURALBENCH_EXTRACT_CPUS = "1"

benchopt run tracks/bci_decoding --config experiments/configs/training_nb029_fbcsp.yml -s FilterBankCSP
```

The output folder will be `tracks/bci_decoding/outputs/FilterBankCSP`. Its
`training_state.pt` permits safe resume after interruption; `weights.pt` is the
only trained artifact needed for a later inference package.

## Result

NB-029 completed with `balanced_accuracy_cell_mean = 0.3088017357` across 8
cells in `63.6838 s`. Session mean was `0.3085019518`, pooled balanced accuracy
was `0.3087971182`, and accuracy was `0.3072847682`.

This is `-0.1129671150` below the predeclared FilterBankLogCov reference
(`0.4217688507`). The promotion criterion is not met; do not run the seed-46
replication. Keep the simpler FilterBankLogCov representation as the candidate
and treat supervised CSP projection as a closed negative branch.
