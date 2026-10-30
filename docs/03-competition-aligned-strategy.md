# Competition-aligned strategy correction

## What changed

The sealed Track 2 evaluation mixes later sessions from participants represented
in the public PROTEUS release with entirely new participants. However, a
submission's `predict(X)` receives only a `(1, 41, 480)` EEG tensor. It does
not receive participant, session, run, or interface metadata.

Therefore a submission cannot dispatch to a known participant-specific head.
The earlier proposal to use such dispatch is withdrawn; it is not executable
under Codabench's model-facing contract.

## What remains useful from the session-shift idea

- Train one global model on all permitted public labelled data.
- Use the public BIDS entities only offline to create a small chronological
  development audit: P04 and P10 expose sessions 1--3; the other eight public
  PROTEUS participants expose session 1 only.
- Train on all session-1 command recordings and test on later P04/P10 sessions.
  This evaluates temporal robustness but contains only two repeated
  participants, so it is a diagnostic rather than a selection leaderboard.
- Keep the deployed model subject-agnostic.

## Highest-upside deployable direction

The contract explicitly permits stateful, label-free adaptation inside a
session, then resets a deep-copied model before the next session. The next
implementation candidate is therefore causal running normalization (and, only
if it passes the chronological audit, conservative adaptive batch-normalization
statistics). It uses only the current and earlier windows and requires no
withheld metadata or labels.

## REVE caveat

NeuralBench's REVE benchmark recipe fits a scaler over a whole recording. That
is not causal under the Codabench contract, so its local NeuralBench score is
not a submission-ready estimate. Any future REVE submission must normalize
inside `predict` using only the current or preceding window(s).

## Sources

- `codabench/pages/scientific_faq_bci.md` in this repository: sealed split,
  exact input contract, metadata restriction, and permitted adaptation.
- `tracks/bci_decoding/README.md`: fixed competition preprocessing and stream
  behavior.
