# NB-084 hybrid fusion + causal AdaBN package

## Candidate

NB-074 hybrid H (all-public fit, 24 nets + balanced causal covariance) with
causal adaptive BatchNorm at inference: each BatchNorm layer of the twelve
band-power nets uses the training statistics blended, with weight 30
pseudo-windows, with the cumulative statistics of the current session's windows.
Weights are unchanged from NB-074.

## Evidence (development only)

NB-081: AdaBN neutral on LOSO, +0.035 on P04/P10 later sessions for the Shallow
pair. NB-083, full hybrid, pre-declared combined gate: LOSO `-0.0090` (bound
`-0.01`), known later sessions `+0.0386` improving 3/4 (bound `+0.02`, 3/4). The
sealed test is half later sessions of known participants, which is why the gate
is combined rather than LOSO-only. No competition score selected any choice.

## Package

- `submissions/NB-084-hybrid-adabn/` and `.zip` (gitignored): `submission.py`,
  `weights.pt` (identical to NB-074).
- weights SHA-256 `912F3B089C22472F6230A9CB88060F70686C5FABC111DE556749135BD3F3C536`.
- submission.py SHA-256 `ED2E951516320570B968E12317BFD563DD40F5C1281AA999D3D05568DBFE010E`.
- ZIP SHA-256 `7F8057D4362AF070ACC6078EB6DD9FB98B597794196D0E8F9311EE07EB51DAB0`.
- Mutable per-session state, all cleared by `reset_state()`: covariance running
  log reference, alignment running covariance sum, AdaBN running sums per layer.

## Replay status

`scripts/verify_nb084_package.py`: AdaBN parity with the NB-083 offline code
(max difference 4e-7), batch equals one-window, deep copy and reset
deterministic, reset restores first-window behaviour. Full Benchopt replay is
blocked by the missing `benchmark_utils.metrics`.

## Leaderboard

Submitted 2026-11-07 to the sealed phase (3rd of 5): cell-mean balanced
accuracy `0.737` (pooled `0.737`, accuracy `0.737`, about 429 s), rank 55,
leader `0.838`. The warm-up closed 2026-11-01; NB-069 (`0.683`) and the first
submission (`0.64`) were sealed scores as well. Local replay of this package
through the organisers' streaming evaluator on the public test participants
gives `0.9974` (`scripts/replay_official_stream.py`), confirming the server
data are private. Two sealed submissions remain, at most one per day.
