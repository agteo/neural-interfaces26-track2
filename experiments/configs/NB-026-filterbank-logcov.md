# NB-026 — filter-bank log-covariance classifier

## Question

Can a fixed spectral-spatial covariance representation improve on the
stateless normalized EEGNet baseline under the official Track 2 stream
contract?

## Fixed design

- Input: the supplied EEG tensor only; no metadata, session state, labels, or
  future windows at inference.
- Representation: seven fixed bands (`1–4`, `4–8`, `8–13`, `13–20`,
  `20–30`, `30–45`, `45–70` Hz), regularized channel covariance, matrix-log,
  and upper-triangle vectorization.
- Classifier: global linear head trained with AdamW for 30 epochs after a
  training-split-only feature standardization pass.
- Inference: static and label-free. No whole-recording fitting and no mutable
  state, so the model is safe under per-session deep-copy/reset semantics.
- Recovery: full training state is saved after every epoch locally.

## Command

```powershell
benchopt run tracks/bci_decoding --config tracks/bci_decoding/training.yml -s FilterBankLogCov
```

Keep `TRACK2_DATA_DIR` and `NEURALBENCH_EXTRACT_CPUS` set as for NB-024. The
dataset is already prepared.

## Promotion rule

Promote only if the official `balanced_accuracy_cell_mean` exceeds NB-025's
`0.3508993403` while retaining the full streamed submission contract. If it
does not, retain NB-025 as the official-contract baseline and investigate
self-supervised/pretrained representations rather than tuning filter bands on
the public score.

## Result

NB-026 completed with `balanced_accuracy_cell_mean = 0.4188219356` across 8
cells in `147.4123 s`. Session mean was `0.4179812207`, pooled balanced
accuracy was `0.4172702559`, and accuracy was `0.4158940397`.

This is `+0.0679225953` over NB-025, making the covariance representation the
strongest official-contract result so far. It is a single global seed, so the
next action is one exact seed-43 replication—not filter-band tuning and not an
upload yet.
