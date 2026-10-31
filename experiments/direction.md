# Track 2 research direction

## North star

Decode one of three cued mental commands from streamed EEG windows while
generalising from a participant's earlier sessions to their later sessions.
The deployed model receives one window at a time and may adapt within a session
only; all state must reset before the next session.

## What the public data can and cannot tell us

The public PROTEUS release is the correct starting point for engineering and
architecture selection: it has the three commands, 41 EEG channels, 4-second
windows, and the competition preprocessing chain. NeuralBench evaluates it
with held-out subjects, however. The sealed competition tests a different
shift: later sessions for known participants. A public score is therefore a
development signal, not a prediction of the leaderboard.

## Direction 1 — lock down a reproducible baseline

The first promotion is operational, not a score claim:

```text
prepared PROTEUS cache
→ seed-33 retained EEGNet checkpoint
→ resolved configuration + environment record
→ recorded streamed balanced accuracy
```

Use `NB-001` for this baseline. Do not tune preprocessing or architecture
until its checkpoint and run record are preserved.

NB-001 completed with `test/bal_acc_stream_mean = 0.29919` and its preliminary
submission was accepted. The organizer's reported public EEGNet mean is 32.6%,
which is itself below the 33.3% constant-class reference. Therefore this
single seed is not a diagnosis: complete the unchanged seeds 34 and 35 before
altering the baseline.

## Direction 2 — measure variance before claiming improvement

The fixed EEGNet series is complete: seeds 33/34/35 yielded streamed balanced
accuracies of `0.29919`, `0.28905`, and `0.35608`, respectively (mean
`0.31477`, sample SD `0.03613`). Keep windowing, filtering, split, training
budget, and checkpoint-selection policy fixed for architecture comparisons.

## Direction 3 — test one hypothesis at a time

After the seed series, start with low-cost, contract-safe comparisons:

1. EEGNet data-normalisation or augmentation ablations applied inside the
   model, if their inference behaviour is fully reproducible.
2. A stronger spatial-temporal model (CTNet is the first official reference
   and now the public baseline).
3. Teacher–student distillation after CTNet's three-seed comparison: transfer
   frozen CTNet logits to an EEGNet student using hard-label cross entropy plus
   temperature-scaled KL loss. It targets generalization and compact inference,
   not faster training; see `experiments/configs/NB-007-distillation.md`.
4. A pretrained representation such as REVE only after the end-to-end baseline
   is stable and its preprocessing/checkpoint provenance is recorded.
5. Stateful within-session adaptation only with an explicit `reset_state()`
   design and a proof that no state crosses session boundaries.

CTNet has now completed its matched seed series at `0.35479 ± 0.00577`, above
EEGNet's `0.31477 ± 0.03613`. It is the active public performance baseline.
The full CTNet-to-EEGNet distillation branch is closed: NB-007 through NB-012
all failed to exceed the ordinary EEGNet seed-33 result (`0.29919`), with the
strongest ensemble-teacher attempt reaching only `0.28499`. Retain those runs
as negative results; do not tune this formulation further.

The next CTNet intervention is a no-training, direct logit ensemble of the
three retained CTNet checkpoints. It preserves the preprocessing and streamed
contract while testing whether independently seeded CTNets make complementary
errors. Promote it only if its public streamed result clears the individual
CTNet seed-series mean; otherwise keep the best single CTNet checkpoint as the
submission candidate and move to a separately predeclared CTNet ablation.

NB-013's three-member mean-logit ensemble reached `0.36700`; NB-015's equally
weighted addition of seed 36 fell to `0.36170`. Close the unweighted
add-a-seed branch. The next bounded CTNet test is a single validation-weighted
three-member ensemble (NB-016), with weights fixed solely from checkpoint
validation metadata. If it does not improve on NB-013, move to architecture
diversity rather than further public-test ensemble tuning.

NB-016 scored `0.36167`, below NB-013. The equal-weight three-member ensemble
is therefore frozen as the CTNet candidate; do not add members or tune weights
on this public split. The next research branch must add independent
architecture/representation diversity, beginning with a separately documented
REVE screen rather than another CTNet ensemble variant.

NB-017's REVE seed-33 screen reached `0.36866`, narrowly exceeding NB-013's
`0.36700`. This supports the architecture-diversity hypothesis but is a
one-seed result with different required preprocessing. The next gate is fixed
REVE replication at seeds 34 and 35; do not tune REVE or test CTNet+REVE
fusion until that series is complete.

The fixed REVE seed series completed at `0.37184 ± 0.01746`, above CTNet's
`0.35479 ± 0.00577`. REVE is now the strongest single-model family, though its
variance is higher. The next experiment is a direct three-REVE mean-logit
ensemble, which is contract-safe because every member shares the same REVE
preprocessing. Defer CTNet+REVE fusion: their preprocessing paths differ and
must be reproduced independently inside a future submission/evaluation wrapper.

The corrected NB-020 three-REVE ensemble scored `0.38551`. It improves on the
family mean and the CTNet ensemble, so seed diversity is useful, but it falls
short of NB-018's `0.39067`. Freeze uniform REVE logit averaging and retain
NB-018 as the leading submission candidate. Any further REVE ensemble must
derive its rule entirely from validation data (for example, validation-fixed
weights or calibrated probabilities) before one final public evaluation.

NB-022 is that final bounded ensemble check: validation-balanced-accuracy
weights combined with probability, rather than raw-logit, averaging. This
addresses different confidence scales without choosing parameters from the
public-test score. If it does not beat NB-018, close this three-member REVE
ensemble branch.

NB-022 scored `0.3855048`, effectively tied with NB-020's `0.3855056` and
below NB-018. The validation-derived weights were near-uniform, so the result
does not support additional three-member weighting or calibration searches.
That branch is closed; retain NB-018 as the REVE submission candidate.

NB-023 confirms that CTNet and REVE can be safely aligned after their native
preprocessing, and they have low prediction agreement (`0.41161`). However,
the fixed equal-probability validation fusion (`0.55724`) is below standalone
NB-018 REVE (`0.57326`). Treat the strong oracle bound as a future research
lead, not a justification for public-split routing or weight tuning. Close the
uncalibrated cross-family fusion path and retain NB-018.

## Competition-contract correction

The sealed task includes later sessions of represented participants as well as
new participants, but `predict(X)` receives EEG only: no subject, session, run,
or interface metadata. Participant-specific model dispatch is therefore not a
valid submission strategy. The public data permits only a small chronological
audit (P04 and P10 have sessions 1--3); use it to assess a *global* model's
temporal robustness, not to choose participant heads. The next deployable
branch is causal, label-free within-session adaptation, beginning with running
input normalization. See `docs/03-competition-aligned-strategy.md`.

Every competition-facing experiment must pass
`docs/04-track2-compliance-checklist.md` before it is run or packaged. In
particular, no whole-recording test scaling, hidden metadata, future-window
look-ahead, cross-session state, or sealed-score tuning is permitted.

The official-contract paired normalization experiment is complete. NB-025's
stateless current-window normalization reached `0.35090`, exceeding NB-024's
causal running-statistic version (`0.34018`) by `0.01071`. Keep stateless
window normalization, close this running-state design, and shift to a
different representation rather than tuning its EMA schedule.

For each candidate, run a seed-33 screen, then a matched confirmation, then
seeds 34 and 35 before promotion. Never select a model using the sealed split.

## Reproducibility rule

Every serious run needs a retained checkpoint, resolved config, package
versions, GPU/driver, elapsed time, metric, and exact code revision. Record
the outcome in `experiments/ledger.csv` and add the corresponding
`experiments/configs/NB-XXX.md` record before starting the next branch.

## Current official-contract direction

The research path has now moved from NeuralBench proxy architectures to the
submission-facing Benchopt stream contract. The central finding is that a
static, global spatial-covariance representation transfers much better than
the earlier neural baselines under that contract.

The original filter-bank log-covariance family (NB-026--028) reached
`0.42177 ± 0.00792` cell-mean balanced accuracy. Supervised one-vs-rest CSP
(NB-029) collapsed to `0.30880`, so do not pursue feature projection or a CSP
parameter sweep. Analytic per-window OAS covariance shrinkage changed only the
estimator while retaining all spatial coordinates; it replicated at
`0.43898 ± 0.01191` over NB-030--032. NB-032 is the strongest individual OAS
seed (`0.45245`) and its self-contained package has been submitted.

NB-033 is the one active representation test: concatenate the full-window OAS
features with fixed early, middle, and late thirds of the same input window.
It must beat the OAS family mean (`0.43898`) before an unchanged seed-50
replication is justified. If it fails, retain OAS and pivot away from more
minor covariance variants toward a separately predeclared higher-capacity
representation, rather than tuning temporal boundaries on warm-up feedback.

