# NB-087 hybrid fusion + causal AdaBN + causal prior equalisation package

## Candidate

NB-084 (NB-074 hybrid H, all-public fit, causal AdaBN) plus label-free causal
class-prior equalisation at the decision level: the fused probabilities are
corrected by the log of their running session mean (uniform prior, 30
pseudo-windows; gamma 1). Weights unchanged from NB-074 / NB-084.

## Evidence (development only)

NB-085 showed the NB-084 loss is subject-specific class collapse (P04 class 1,
P10 class 0) with predicted class frequencies skewed against balanced cues.
NB-086, pre-declared primary variant: LOSO `+0.0137` (6/8), P04/P10 later
sessions `+0.0309` (4/4; P04 0.586 / 0.596, P10 0.831 / 0.893); combined gate
passed; all 18 grid variants positive on both scopes. No competition score
selected any choice.

## Package

- `submissions/NB-087-hybrid-adabn-prior/` and `.zip` (gitignored): `submission.py`, `weights.pt`.
- weights SHA-256 `912F3B089C22472F6230A9CB88060F70686C5FABC111DE556749135BD3F3C536` (identical to NB-074 / NB-084).
- submission.py SHA-256 `120633E1C0B8CAC2828488A183FED25868ECFB859572A7AC36F13B103BE52200`.
- ZIP SHA-256 `9BF43F43B210662549516B95E1BEA6F25012CDE3C7D62A9D1B241BB272A5F950`.
- Mutable per-session state, all cleared by `reset_state()`: covariance running
  log reference, alignment running covariance sum, AdaBN running sums per layer,
  fused-probability running sum and count.

## Replay status

`scripts/verify_nb087_package.py`: all checks pass (see the config doc).
`scripts/replay_official_stream.py --package submissions/NB-087-hybrid-adabn-prior`
(repo `.venv`, `TRACK2_DATA_DIR` set): 0.9987 in-sample on the public test
participants, i.e. the package runs end-to-end under the organisers' evaluator.

## Leaderboard

Not submitted. Two sealed submissions remain (one per day, until 2026-11-21).
Expected sealed range 0.74--0.78.
