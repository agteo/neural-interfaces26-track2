# NB-087 — NB-084 re-packaged with causal class-prior equalisation

Status: packaged 2026-11-07; verified; not submitted (user's call; 2 sealed submissions remain).

Weights are byte-identical to NB-084 and NB-074 (`weights.pt` SHA-256 912F3B089C22472F6230A9CB88060F70686C5FABC111DE556749135BD3F3C536).
The only change is in `submission.py`: after the fixed 0.40 / 0.10 / 0.50 fusion,
the running mean of the fused class probabilities over the current session
(current and earlier windows, blended with a uniform prior of 30 pseudo-windows)
is estimated, and 1.0 times its log, relative to uniform, is subtracted from the
fused log-probabilities before the argmax (NB-086 primary variant, pre-declared).
The running sum lives in `FusionModel._prior_sum / _prior_count`, is cleared by
`reset_state()`, and uses no labels or metadata. `fused_probabilities()` exposes
the pre-equalisation probabilities for verification only.

Package: `submissions/NB-087-hybrid-adabn-prior/` and `.zip` (gitignored), root
entries `submission.py` (SHA-256 120633E1C0B8CAC2828488A183FED25868ECFB859572A7AC36F13B103BE52200) and `weights.pt`; ZIP SHA-256 9BF43F43B210662549516B95E1BEA6F25012CDE3C7D62A9D1B241BB272A5F950.

Local checks (`scripts/verify_nb087_package.py`): weights identical to NB-084;
equalisation step matches the NB-086 offline function to 3e-16; package
`predict` equals the offline function applied to the package's own fused
probabilities (P04 s3); batched and one-window predictions identical; deep copy
plus reset reproduces the sequence; reset restores first-window behaviour.
In-sample replay on the four P04/P10 later streams is class-balanced (not a
score). Official-stream replay (`scripts/replay_official_stream.py`, repo venv,
seed 42): 0.9987 cell-mean on the public test participants, in-sample as for
NB-084 (0.9974), confirming the package runs end-to-end under the kit.

Evidence: NB-086 combined gate vs the NB-084 configuration, LOSO +0.0137 (6/8),
P04/P10 later sessions +0.0309 (4/4), all 18 grid variants positive on both
scopes. Expected sealed range: 0.74--0.78 (NB-084 scored 0.737).

## Submission (user)

Upload `submissions/NB-087-hybrid-adabn-prior.zip` to the Track 2 sealed phase.
