# NB-069 band-power fusion package

## Candidate

Frozen NB-067 fusion fit on all ten public subjects (2,655 windows): 0.40 causal
subject-balanced OAS covariance LR, 0.10 multiscale temporal 3-seed ensemble,
0.50 mean of Shallow, wide-Shallow and FBCNet-style 3-seed ensembles. Output
probabilities are averaged and argmax is taken.

## Evidence

LOSO (8 subjects) `0.6318`; NB-057 `0.5832`; covariance only `0.5408`. P10 guard
(NB-068): session 2 `0.7303`, session 3 `0.8138` versus covariance `0.6211` /
`0.6071`. No public competition score selected any choice.

## Package

- `submissions/NB-069-bandpower-fusion/` and `.zip` (gitignored); root entries
  `submission.py`, `weights.pt` (one dict: `cov` state_dict, `nets` state_dicts).
- weights SHA-256 `6E1FAB5B43BDC1A3943B2CBD5A2412BF08BA0CE7059119727D160D258234A95B`.
- ZIP SHA-256 `4FCDF0656252161D37797A5BB0F43291412B82CE5C32C050C90AF05A0D8F9AA8`.
- Only the EEG window is read; the only mutable state is the covariance session
  reference, cleared by `reset_state()`. The nets are window-local.

## Replay status and expectation

Local one-window replay with reset and deep copy is deterministic and balanced
across classes. Full Benchopt replay is blocked by the missing
`benchmark_utils.metrics` (as for NB-045). There is no valid held-out score.
Plan on roughly 0.55-0.70 on the sealed split (inference, not a measurement).
