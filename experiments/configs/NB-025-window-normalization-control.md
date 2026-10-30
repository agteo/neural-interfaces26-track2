# NB-025 — stateless window-normalization control

## Question

Does NB-024's running within-session state improve the official streamed
metric, beyond the effect of ordinary per-window normalization?

## Fixed design

- Same Track 2 Benchopt public PROTEUS workflow, global EEGNet, seed, Adam
  optimizer, `20` epochs, and per-window channel normalization as NB-024.
- Training and inference normalize each window using only that window's
  channel-wise mean and variance.
- No running means, variances, windows, labels, metadata, future-window
  access, downloads, or writes inside `predict`.
- `reset_state()` is an explicit no-op because no mutable inference state
  exists.
- Per-epoch full-state checkpoint supports safe local resumption.

## Command

```powershell
benchopt run tracks/bci_decoding --config tracks/bci_decoding/training.yml -s WindowNormEEGNet
```

Keep the `TRACK2_DATA_DIR` and `NEURALBENCH_EXTRACT_CPUS` variables from
NB-024 set in this PowerShell session; the dataset is already prepared.

## Decision rule

Compare official `balanced_accuracy_cell_mean` with NB-024 (`0.3401844063`).
If NB-024 is materially higher, retain causal normalization and next test a
single conservative adaptation refinement. If it is tied or lower, close this
running-statistic design and move to the representation path instead.

## Result

NB-025 completed with `balanced_accuracy_cell_mean = 0.3508993403` across 8
cells in `49.7589 s`. Session mean was `0.3505850823`, pooled balanced accuracy
was `0.3513359776`, and accuracy was `0.3496688742`.

This is `+0.0107149340` above NB-024's running-normalization result. The
paired result closes the running-statistics variant: per-window normalization
is beneficial, but carrying those statistics across a session is harmful in
this implementation. Retain this stateless model as the official-contract
baseline and move to a new representation rather than another adaptation
schedule.
