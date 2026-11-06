# NB-074 hybrid fusion package

## Candidate

Hybrid H fitted on all ten public subjects (2,655 windows): 0.40 causal
subject-balanced OAS covariance LR, 0.10 mean of multiscale temporal ensembles
(unaligned and causally aligned), and 0.50 mean of six band-power ensembles
(Shallow, wide Shallow and FBCNet-style, each unaligned and aligned). Each ensemble
is three seeds; outputs are probabilities averaged, then argmax.

## Evidence (development only)

LOSO (8 subjects) `0.6719` versus NB-067/069 blend `0.6318` (+`0.0401`, 8/8). P10
guard (NB-073): `0.7670` / `0.8383` versus same-run NB-067 `0.7354` / `0.8086`. No
competition score selected any choice. NB-069 scored `0.683` on the leaderboard
(first submission `0.64`); expect a modest step, roughly 0.69--0.72 (inference).

## Package

- `submissions/NB-074-hybrid-fusion/` and `.zip` (gitignored): `submission.py`, `weights.pt`
  (covariance head, 24 nets, alignment prior).
- weights SHA-256 `912F3B089C22472F6230A9CB88060F70686C5FABC111DE556749135BD3F3C536`.
- ZIP SHA-256 `387E5FA70CD4818CFA90CFEB4B8330DB4DFA6CFE2476001CFA05F1B1FDBB9787`.
- Only the EEG window is read. Mutable per-session state (cleared by `reset_state()`):
  covariance running log reference and the alignment running covariance sum.

## Replay status

Alignment in `submission.py` matches the training-time code exactly (max diff 0.0).
One-window replay with deep copy and per-session reset is deterministic and
class-balanced (253/252/252); reset restores first-window behaviour. Full Benchopt
replay is blocked by the missing `benchmark_utils.metrics` (as for NB-045/069). No
valid held-out score exists. Not submitted; submission is the user's call.
