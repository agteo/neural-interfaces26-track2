# NB-045 all-public final-fit package

## Candidate

NB-045 uses the frozen NB-037 causal OAS/log-covariance pipeline fit on all ten
permissible public labelled subjects. The inference implementation is unchanged;
only `weights.pt` differs. It is an all-public final fit, not a new model or a
score-selected change.

## Package

- Folder: `submissions/NB-045-all-public-final-fit/` (gitignored).
- Archive: `submissions/NB-045-all-public-final-fit.zip` (gitignored).
- Root entries verified: `submission.py`, `weights.pt`.
- Weight SHA-256: `43ACE880FDBDA1C4E4CE1F1C3B3813CE1C35AFACFAFAB9C81306B6997FBF4095`.
- ZIP SHA-256: `22817E06560197D3447B91F9CABEF45350B10462E9F12F9F918A4E70D9F18706`.

## Expected score

There is no valid local held-out score for this fit: it consumed every public
subject. The best calibrated reference is NB-037's 0.5154 local stream score;
NB-039's eight-subject A/B was 0.5058, while NB-044 showed a large benefit from
including P10 session 1 for P10's later sessions. These conflict, and the sealed
mix of known and new participants is unknown.

Use **about 0.51 cell-mean balanced accuracy** as the central expectation, with
a deliberately broad planning range of **0.47–0.55**. This is an inference from
the available diagnostics, not an evaluated score or a selection criterion.

## Replay status

The package passed archive-structure validation. Local Benchopt replay is
blocked before model loading because this checkout lacks
`benchmark_utils.metrics`, required by `tracks/bci_decoding/objective.py`.
This is a local harness dependency issue; it does not alter package contents.
Do not use a later replay score to tune NB-045.
