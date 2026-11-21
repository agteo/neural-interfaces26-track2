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

NB-033 tested full-window OAS features plus fixed early, middle, and late
thirds. It reached only `0.38825`, `-0.05073` below the OAS mean, so close the
temporal multi-view branch without a seed-50 replication. Retain full-window
OAS and pivot away from shorter-window covariance variants toward a separately
predeclared higher-capacity representation, rather than tuning temporal
boundaries on warm-up feedback.


## Revised direction (2026-11-01): fix the measurement, then the representation

A review of NB-001--033 against the Riemannian-EEG literature (Kobler et al.,
TSMNet, NeurIPS 2022; Chu et al. on label shift under Riemannian centering)
changed the plan. This supersedes the "higher-capacity representation" pivot
above. Reasons:

- **Measurement is the bottleneck.** Public scoring is 8 cells (4 streams on
  the 2-subject public test), and the OAS seed SD (`0.012`) is about the size of
  every effect we have claimed (OAS gain `+0.017`). A linear head on a convex
  problem should have no seed variance; ours does because it is 30 epochs of
  AdamW with no convergence check or regularization search.
- **The head is over-parameterized.** 7 bands x 861 features = 6,027 inputs for
  1,900 labelled windows from 8 development subjects.
- **Selection has used the public test/warm-up score.** From here on it does
  not.

### Development protocol (NB-034 onward)

- Cache the per-window OAS band covariances once
  (`scripts/cache_oas_covariances.py` -> `tracks/bci_decoding/outputs/NB-034/oas_cov.npz`;
  1,521 train / 379 val / 755 test windows; subjects 0,1,2,5,6,9 / 4,7 / 3,8).
- Select by **leave-one-subject-out CV over the 8 train+val subjects**, scored
  with the official cell-mean balanced accuracy, and report fold SD
  (`scripts/run_nb034_convex_head_cv.py`). Compare configurations on the same folds.
- Touch the public test split (2 subjects) only as a single untouched check per
  configuration, fitting on all 8 development subjects. No Codabench warm-up
  submission for a candidate that has not won in CV by more than the paired
  fold-to-fold noise.
- Caveat: LOSO measures cross-subject generalization, not the sealed
  later-session shift. The P04/P10 chronological audit remains the only
  session-shift diagnostic and is not a selection set.

### Ordered hypotheses

1. **NB-034 -- deterministic convex head.** Replace seed-trained AdamW with
   L2 logistic regression / shrinkage LDA, regularization chosen by LOSO.
   Removes seed variance; makes later comparisons meaningful.
2. **NB-035 -- dimension reduction and geometry.** Tangent space at the
   training Riemannian mean vs. log-Euclidean; PCA before the head; drop the
   45--70 Hz (likely EMG/line-noise) and 1--4 Hz bands. All judged by LOSO.
3. **NB-036 -- label-free causal Riemannian re-centering within a session.**
   Whiten each window by a running mean covariance of earlier windows of the
   same session (reset per session), blended toward the training mean until
   ~20 windows. Train with the same per-recording recentering. This is a
   different mechanism from the failed NB-024 (raw-signal running norm).
   Pre-check class balance per session first: centering assumes balanced
   classes and misaligns under label shift. Must pass
   `docs/04-track2-compliance-checklist.md`.
4. **NB-037 -- running prior balancing** of the logits toward uniform predicted
   class frequency (balanced-accuracy metric, cued balanced classes). Only if
   NB-036's session-level audit shows balanced classes.
5. **NB-038 -- subject-level bagging** of heads (resample participants) instead
   of seed ensembles.
6. **Deferred, lower odds:** TSMNet-style SPD network with domain-specific
   batch norm; feature-level (not probability) fusion of REVE embeddings with
   covariance features, which needs causal normalization inside `predict`.
7. **Closed, do not reopen:** deep-model tuning, distillation, temporal-view
   covariances, CSP, uniform/weighted seed ensembles.

Each step is promoted only if it improves LOSO cell-mean balanced accuracy on
paired folds; a package is built only from a CV-selected configuration.

### Outcome of NB-034/035 (2026-11-01)

The LOSO sweep (`experiments/configs/NB-034-035-convex-head-cv.md`) finished
without a promotable result. Logistic-regression C, shrinkage LDA, tangent
space versus log-Euclidean, and band ablations all land at 0.46--0.50 LOSO
cell-mean with fold SD 0.10--0.13; the best (tangent LR C=1e-3, 0.4991) beats
log-Euclidean (0.4868) by a paired +0.012 with SE 0.024. PCA to 64 components
hurts tangent features. Dropping 45--70 Hz is free; dropping 1--4 Hz is not.
Steps 1 and 2 above are therefore closed as head/geometry tuning, and the
default is now log-Euclidean LR C=1e-3. One gap remains: the deployed AdamW
head was never scored under the LOSO folds, so a convex head is not yet shown
to beat it. Proceed to step 3 (NB-036 causal re-centering), evaluated on the
same folds.

### Outcome of NB-036 (2026-11-01)

Causal within-session Riemannian re-centering is the first result that clears
the LOSO noise: the pre-declared primary (`ai_causal_n30`) scored `0.5408`
against `0.4868`, a paired `+0.054` (SE `0.015`) improving 7 of 8 folds, with a
static-reference control at `+0.007` and a non-causal oracle at `0.5640`. It
passes every pre-declared rule (`experiments/configs/NB-036-session-recentering.md`).
Promote it to a packaging candidate. Revised order:

1. **NB-037 -- packaging the NB-036 primary.** Implement a self-contained
   `Solver` whose running state (sum of band log-covariances, window count) is
   cleared by `reset_state()`; train the LR head on training sessions processed
   by the same causal pipeline; pass `docs/04`; run the official Benchopt
   stream locally (first real `B = 1` test). Compare with NB-032 (`0.4524`)
   on the official cell-mean before any upload.
2. **NB-038 -- bounded refinements on LOSO only:** `n0` in a small pre-declared
   set (including `n0 = 10` and `0`), dropping the 45--70 Hz band, and re-tuning
   C once under re-centering. Pre-declare a primary; do not mix with 1.
3. **Prior balancing and subject-level bagging** (the former NB-037/038) move
   down: they add value only if recentered features still leave a class bias or
   a variance problem.
4. **Still unresolved:** the deployed AdamW head under LOSO, and the sealed
   later-session shift. Neither is measurable on the public data beyond the
   P04/P10 audit; use `ai_causal` vs. `none` on those sessions as a sanity
   check, not a selector.

### NB-037 design (2026-11-01)

NB-037 is now designed (`experiments/configs/NB-037-session-recentered-solver.md`):
the NB-036 primary as a deterministic, self-contained `Solver` with
`reset_state()`-cleared session state, trained on the public train split and
checked through the official one-window stream. Its acceptance rule is
pre-declared: official cell-mean above NB-032's `0.4525` and within `0.05` of
NB-036's public-test `0.5058`; a larger shortfall means a path mismatch to
debug, not a parameter to tune. NB-038 (bounded `n0`, 45--70 Hz, C refinements
on LOSO) starts only after NB-037's stream result is in.

Operational lesson: leave `COMPET_SUBMISSION_DIR` unset for training runs. A
stale value made the NB-033 run overwrite the `NB-032-oas-logcov` staging folder
(the uploaded ZIP is intact). Package from fresh folders.

### Outcome of NB-037 (2026-11-01)

The NB-036 primary survived implementation as a streamed solver: official
cell-mean `0.5154` against NB-032's `0.4525` (`+0.063`), in line with NB-036's
public-test `0.5058`. All pre-declared acceptance criteria pass
(`experiments/configs/NB-037-session-recentered-solver.md`). It replaces NB-032
as the leading submission candidate.

Order of work now:

1. **Package and replay NB-037** from a fresh folder (local replay must
   reproduce `0.5154`), record the ZIP hash, then use one warm-up submission as an
   integration check. Treat the warm-up score as confirmation, not tuning signal.
2. **NB-038 -- bounded refinements, LOSO-judged only:** `n0` in a small
   pre-declared set (including 0 and 10), dropping the 45--70 Hz band, and one C
   re-tune under re-centering, with a pre-declared primary. Do not judge them on
   the public test split again.
3. Later, lower priority: prior balancing, subject-level bagging, the deployed
   AdamW head under LOSO, and a train+val final fit.

NB-037 is packaged (`docs/08-nb037-session-recentered-submission-package.md`):
an inference-only `submission.py` replayed locally at `0.515352`, matching the
training run. The ZIP awaits a warm-up submission as an integration check; NB-038
(LOSO-judged refinements) is next. Also: `docs/07`'s replay command used
`training.yml` (`training=True`), which retrains and overwrites the folder; the
inference-only replay is documented in `docs/08`.

NB-038 is designed (`experiments/configs/NB-038-recentering-refinements.md`): seven
LOSO-only variants around the NB-037 model, with `b6_n10` (`n0 = 10`, no 45--70 Hz
band) pre-declared as the primary and an adoption bar of a paired `+0.02` on at
least 6 of 8 folds. The public test split is not scored.

### NB-039 design (2026-11-01)

NB-039 (`experiments/configs/NB-039-more-training-subjects.md`) tests the cheapest
remaining lever: the deployed model uses 6 of the 10 public subjects. It first
measures a LOSO learning curve over the number of training subjects (k = 2, 4, 6,
7), then, only if the curve says more subjects help, fits offline on 8 subjects
behind a parity gate against NB-037's weights and stream-checks it on the same
four test sessions. A final 10-subject fit is an optional, unverifiable step left
to the user. Next candidates after NB-039: running logit centering, a stretch
step after re-centering, and online pseudo-label adaptation.

### Outcome of NB-038 (2026-11-01)

The pre-declared primary (`n0 = 10`, no 45--70 Hz band) scored LOSO `0.5459`
against `0.5408` (paired `+0.005`, SE `0.008`, 5/8 folds), failing the `+0.02` /
6-of-8 adoption bar. No diagnostic variant reached it either. NB-037 is
unchanged and these knobs are closed. The one observation worth following up is
that the first 20 windows of a session are ~7 points less accurate than the rest:
the early-session prior, not `n0`, is where the remaining headroom to the
whole-session oracle (`0.564`) lies. NB-039 (more training subjects) is next;
after it, a label-free logit/prior correction and a stretch step.

### Outcome of NB-039a (2026-11-01)

LOSO against the number of training subjects: `0.457` (k = 2), `0.494` (4),
`0.534` (6), `0.541` (7). More subjects help (about `+0.02` per subject up to 6),
with the last step down to `+0.007`. The pre-declared reading is met, so proceed
to NB-039b: parity-gated offline fit on the 8 train+val subjects, then a
like-for-like stream check against NB-037's `0.5154`. Expected gain is
`+0.01` to `+0.02`, far short of a 10% boost on its own. The 10-subject final fit
(NB-039c) is only worth its unverifiability if NB-039b behaves.

### Outcome of NB-039 (2026-11-01)

The offline-fit path is verified (parity to `6.9e-8`). The 8-subject model scored
`0.5058` on the official stream against NB-037's `0.5154`: it passes the
pre-declared `>= 0.505` bar by `0.0008` but is no improvement, and the learning
curve says subject count is flattening. NB-037 remains the candidate of record;
NB-039c (a 10-subject final fit) is not pursued. The public test split has now
been read three times and must not select further changes.

Remaining levers, all structural and LOSO-judged: a label-free running logit or
prior correction, a stretch step after re-centering, a better early-session
prior (the first 20 windows are ~7 points less accurate), and online
pseudo-label adaptation of the head. None is likely to deliver a 10% jump alone.

## Revised direction (2026-11-05): protect the reference update

NB-036/037 demonstrated that causal Riemannian re-centering is the strongest
mechanism tested: it improved LOSO cell-mean balanced accuracy by `+0.0540`
over the static log-covariance baseline and survived the streamed solver.
NB-038 found that `n0`, band removal, and LR regularization changes are inside
fold noise. The next branch therefore tests a structural failure mode of the
reference update, rather than reopening those knobs.

NB-037 remains the candidate of record. NB-039's eight-subject model is a
verified alternate package, but is not promoted: its public-stream A/B was
lower and the expected LOSO gain was small. From NB-040 onward, the public
test stream is an integration-only replay after a LOSO-selected configuration
is frozen; it cannot select a variant or change an adoption decision.

1. **NB-040 -- robust causal reference update.** Keep OAS features,
   affine-invariant whitening, `n0=30`, seven bands, and LR `C=1e-3` fixed.
   Test a source-calibrated Huber cap on unusually large log-covariance
   innovations, which may prevent artifacts or abrupt non-task shifts from
   poisoning later predictions. Select only by the paired eight-subject LOSO
   protocol and record cap rates and early/late accuracy. The design is in
   `experiments/configs/NB-040-robust-session-reference.md`.
2. **Only if NB-040 is promoted:** package the frozen primary, check reset and
   copy behaviour, and run one official-stream integration replay. That replay
   checks implementation only.
3. **If NB-040 fails:** run a diagnostic-only audit of base out-of-fold
   predictions: per-class recall, position-in-session cell scores, reference
   movement, covariance outliers, and P04/P10 chronological transfer. Use it
   to choose between a forgetting update for genuine late drift and a compact
   learned SPD representation.
4. **Defer:** uniform-prior/logit balancing and unrestricted pseudo-label
   adaptation. Balanced accuracy and session-level class balance do not imply
   balanced prefixes, so these methods can feed label shift into adaptation.

### Outcome of NB-040 (2026-11-05)

The base reproduced NB-036 (`0.54080`). The pre-declared `huber_q99` primary
scored `0.54190` (paired `+0.00110`, SE `0.00092`, improving 2/8 folds), so it
fails the required `+0.015` and 6/8-fold gates. The diagnostic `huber_q95`
scored `0.54409` (`+0.00328`, 5/8), also too small and non-promotable. Close
the robust-cap formulation and retain NB-037. No public-test score was read.

The next work is NB-041, a diagnostic-only audit of the saved base OOF
predictions and reference movement. It cannot promote a model; it is intended
to distinguish early-session, class-specific, and covariance-outlier failure
modes before selecting another structural hypothesis.

### Outcomes of NB-041--043 (2026-11-05)

NB-042 did not improve LOSO (`0.54039` versus `0.54080`, 3/8 folds), so close
the current-feature clipping branch. NB-043 is more consequential: causal
recentering scored 0.6211 and 0.6071 on later P10 sessions versus static 0.5309
and 0.3989. This one-participant diagnostic motivates NB-044, which isolates
the contribution of P10 session 1 to a global training composition.

### Outcome of NB-044 (2026-11-05)

NB-044 passes its diagnostic rule: adding P10 session 1 to a global fit gains
`+0.1851` and `+0.1778` on P10 sessions 2/3 and slightly exceeds P10-only
training. This supports retaining all permissible earlier participant data in a
future final global fit. It remains one-participant evidence and does not permit
identity-dependent inference.

The next operation is NB-045, an all-public final-fit integration check: fit
the frozen NB-037 pipeline on every permissible public labelled window, package
it, and verify load/reset/deep-copy/one-window replay only. Its stream score
must not choose a configuration; NB-037 remains the verified fallback package.

### NB-045 package status (2026-11-05)

The all-public weights and fresh inference-only archive were built and its root
structure verified. A local replay is blocked before model loading because this
checkout lacks `benchmark_utils.metrics`. There is no valid held-out score for
this fit. Use 0.51 as a central planning expectation (broad 0.47–0.55 range),
inferred from NB-037, NB-039, and the P10 diagnostic; it is not a selection
result. Package details are recorded in `docs/09-nb045-all-public-final-fit-package.md`.

### Outcomes of NB-048--052 (2026-11-05)

Subject-balanced LR is a modest LOSO lead (0.5513) that preserves ordinary P10
transfer. Source-domain static centering improved LOSO to 0.5553 but failed the
P10 guard (0.5956 mean versus 0.6141), so it is not deployable. Close further
normalization variants and move to a temporal-plus-covariance representation.

## Next research branch: learned projected SPD representation

NB-046 is a fixed-capacity screen for a compact learned spatial projection plus
the already proven causal SPD re-centering. It replaces closed feature-clipping
and head-tuning branches with a representation hypothesis that can address both
subject and session variation. LOSO remains the selection metric; P10 later
sessions are a guard only after the model passes LOSO.

### Outcomes of NB-046--049 (2026-11-05)

The projected-SPD (`0.4938`) and Riemannian-prototype (`0.4657`) branches both
failed decisively and are closed. A low-resource head screen found one modest
lead: inverse-subject weighting in the existing causal LR head scored `0.5513`
versus `0.5408` (`+0.0105`, 5/8 folds). Session balancing was neutral and RBF
PCA collapsed. The next guard is P10 session-1-to-later-session transfer under
subject-balanced fitting; no submission score will select it.

### Outcome of NB-053 (2026-11-05)

The raw-temporal CNN was weak on its own (`0.4106` LOSO), but its errors were
not entirely redundant with causal covariance: a pre-fixed 25% temporal
probability blend reached `0.5483` from `0.5408` (`+0.0075`, 5/8 folds). The
paired SE (`0.0110`) and effect both miss the `+0.015` promotion bar, while
larger temporal weights regressed. Close this compact CNN formulation and do
not spend the P10 guard on it. If returning to time-domain modeling, use a
substantially stronger pre-trained or multi-scale representation, not blend
tuning around this result.

### Outcomes of NB-054--055 (2026-11-06)

A larger multi-scale temporal encoder changes the result materially. Parallel
15-, 51-, and 101-sample temporal filters followed by a learned spatial mixer
are weak alone (`0.4636` LOSO), but are complementary to causal covariance.
The pre-declared 35% temporal blend reached `0.5726` versus `0.5408`
(`+0.0318`, SE `0.0106`, 7/8 folds). It also passes the P10 chronology guard:
session 2 rises from `0.6211` to `0.6310`, and session 3 from `0.6071` to
`0.7125`. This is the active candidate. Next work is implementation parity in
an all-public, streamed final-fit package; do not change the blend weight or
use the public competition score to tune it.

### Path to the 0.80 target (2026-11-06)

The 0.80 target requires structural gains beyond small classifier changes.
NB-054 is the active validated candidate at `0.5726` LOSO and passes P10
later-session transfer, but its temporal encoder remains weak on its own.
Work therefore proceeds in this order: (1) a fixed three-seed temporal
ensemble to measure training variance (NB-057); (2) if that is insufficient,
a stronger multi-scale or pretrained temporal representation; and (3)
label-free, reset-safe within-session representation adaptation. Every branch
must first pass eight-subject LOSO and then the P10 chronological guard. The
competition score is an integration result only and may not choose variants.

NB-057's first fold is encouraging but preliminary: its 35% temporal ensemble
blend scored `0.5746` versus `0.5319` for the corresponding single temporal
draw on held-out subject 0. The remaining seven folds determine whether this
is variance reduction or a reproducible improvement.

### Outcome of NB-057 (2026-11-06)

The fixed three-seed ensemble reached `0.5834` LOSO, a `+0.0108` gain over
the single NB-054 blend and `+0.0426` over covariance-only. It improved 5/8
folds, but misses the predeclared `+0.015` incremental gate (SE `0.0081`), so
it is not promoted and does not receive a second P10 guard. Retain NB-054 as
the lighter active candidate. The next high-upside research branch is a
reset-safe label-free within-session temporal adaptation mechanism, rather
than additional seed or blend searches.

### Outcomes of NB-058--060 and next plan (2026-11-06)

Causal temporal-logit centering was a near miss in LOSO (`+0.0111`, 6/8), but
its P10 guard is disqualifying: it drops session 2 by `0.0225` despite a small
session-3 gain. The participant-group OOF stacking formulation failed its
first feasibility fold (`0.5124` versus `0.5746` fixed fusion). Close both
formulations. The next pair shifts representation rather than fusion: NB-061
tests a frequency-aware temporal-spatial encoder with the frozen causal OAS
path; NB-062, conditional on a stronger encoder, tests causal alignment in
embedding space rather than at the classifier logits.

### Outcomes of NB-061--064 (2026-11-06)

Frequency-aware temporal filtering (NB-061), causal embedding alignment
(NB-062), and supervised temporal augmentation (NB-063) all fail their
feasibility gates. Do not reopen these variants. REVE is nonetheless viable as
a *foundation* model: NB-064 rebuilt the cached `brain-bzh/reve-base` pipeline
and restored a local checkpoint, scoring `0.3614` on its legacy public proxy.
That score is below the original REVE result and is not comparable to the
current LOSO/P10 protocol. Its purpose is to enable a future source-only REVE
feature probe alongside the causal covariance anchor.

### Outcome of NB-065 (2026-11-06)

Adding a Shallow-ConvNet-style learner (square/log bandpower inductive bias) to
balanced causal covariance plus the multiscale ensemble reached `0.6131` LOSO,
`+0.0299` over NB-057 (SE `0.0118`, 8/8 folds) and `+0.0723` over covariance
alone. The Shallow ensemble alone scores `0.5851`, so it is the main source.
Next: NB-066 P10 chronological guard, then more bandpower-style diversity and
all-public final fit; do not tune blend weights on LOSO.

### Outcome of NB-066 (2026-11-06)

NB-065 passes the P10 guard: session 2 `0.7337` and session 3 `0.8176` versus
`0.6855` / `0.6921` for the NB-057 fusion and `0.6211` / `0.6071` covariance.
It is the active candidate. The Shallow ensemble alone is nearly as strong on
P10 (`0.7243` / `0.8187`), so band-power-style learners are the most promising
direction. Next: all-public streamed final-fit package, then more
band-power-style diversity.

### Outcome of NB-067 (2026-11-06)

Adding wide-Shallow and FBCNet-style learners gave `0.6318` LOSO with the
pre-declared 0.40 covbal / 0.10 MS / 0.50 band-power blend (`+0.0187` over
NB-065, 6/8). New active LOSO candidate pending the NB-068 P10 guard.

### Outcome of NB-068 (2026-11-06)

NB-067 passes the P10 guard (0.7303 / 0.8138 vs covariance 0.6211 / 0.6071) and is the frozen blend for the all-public final fit (NB-069).

### NB-069 package (2026-11-06)

The frozen NB-067 fusion is fitted on all public data and packaged as `submissions/NB-069-bandpower-fusion.zip` (local replay passes, no valid held-out score). Expected 0.55-0.70 on the sealed split; LOSO 0.6318. Submission is the user's call.

### Outcome of NB-070 (2026-11-06)

Causal spatial whitening of raw windows before the Shallow nets lifts the Shallow ensemble from `0.5851` to `0.6293` LOSO and the NB-067 blend to `0.6558` (`+0.0240`, 8/8). Next: NB-071 P10 guard, then align the other nets (shB, fb, multiscale) and re-package.

### Outcome of NB-071 (2026-11-06)

NB-070 fails the P10 guard (session 3: `0.7934` vs `0.8338`, drop `0.0405` > `0.02`) despite `+0.024` LOSO. Alignment helps new subjects but may hurt known-participant later sessions. Leaderboard (NB-069 `0.683` vs first submission `0.64`) suggests known-participant transfer matters. Next: hybrid aligned+unaligned (NB-072 supplies aligned nets), evaluated on both LOSO and P10.

### Outcomes of NB-072--073 (2026-11-06)

Aligning all net families gives LOSO `0.6723`; the pre-declared aligned+unaligned
hybrid H gives `0.6719` (`+0.0401`, 8/8) and improves both P10 sessions
(`+0.0316`, `+0.0297`), fixing the NB-071 session-3 loss. H is the new candidate;
next is the all-public final fit and package (NB-074). Submission is the user's call.

### NB-074 package (2026-11-06)

Hybrid H is fitted on all public data and packaged as `submissions/NB-074-hybrid-fusion.zip` (local checks pass; not scored; not submitted). LOSO `0.6719` vs NB-069 `0.6318`; P10 +0.03 on both later sessions.

### Outcomes of NB-075--076 (2026-11-06)

Regularising the aligned Shallow net helps: channel dropout + noise `+0.0246`, and
the A+B+C ensemble `0.6629` (`+0.0336`, 7/8). Added to the hybrid (H2) LOSO is
`0.6864` (`+0.0145`), missing the pre-declared `+0.015` gate by `0.0005`; not
promoted. The wide-Shallow and FBCNet-style nets also overfit, so NB-077 applies
channel dropout + noise to them.

### Outcome of NB-077 (2026-11-06)

Regularising shB and fb helps each alone (`0.6327`, `0.6125`) but the blend does
not improve (`0.6818` vs H2 `0.6864`). The band-power ensemble is saturated at
about `0.67`--`0.69` LOSO. More members, seeds and regularisers on the same inputs
will not reach 0.80; the next gains need new information, not more of the same.

### Outcome of NB-078 (2026-11-06)

Causal within-session pseudo-label adaptation of the covariance head, with the
fused nets supplying labels, lowered LOSO from `0.6719` to `0.6365` (`-0.0354`,
1/8 folds); P10-as-subject-9 fell most (`-0.124`). Close this formulation: the
label noise (about 30--50% errors) feeds back into the head. Do not reopen without
a way to reject wrong pseudo-labels.

### Outcomes of NB-079--080 (2026-11-07)

The known-participant specialist idea fails at the gate, not at the specialist:
oracle-dispatched fine-tuned nets gain `+0.0279` over global H on the four
P04/P10 later sessions (4/4), but the covariance fingerprint mis-identifies
P04's later sessions (own posterior 0.08 / 0.17) and cannot reject unseen
participants (false-match 0.916 of windows at tau 0.9). Cross-session covariance
drift is as large as between-participant distance, so no open-set threshold
exists. Closed. NB-080 shows global H at `0.5681` / `0.4709` on P04 sessions 2 / 3
(subtraction recall 0.34 / 0.14) against `0.7516` / `0.8374` on P10: known
participants are not uniformly easy, and every future guard must use both.

What this changes: the remaining headroom is session shift for *both* halves of
the sealed test, and the mechanism must be label-free and identity-free. The
candidates, in order, are (1) stronger causal within-session alignment that
updates the net inputs with a longer memory and re-estimates per-session
feature scaling without pseudo-labels, judged on LOSO + P04 + P10; (2) training
on session-shifted data by treating each of P04/P10's three sessions as separate
domains with covariance-perturbation augmentation, so the nets see
within-participant drift during training; (3) external pretraining for the MI
class. None is expected to reach 0.85; 0.70--0.75 sealed remains the honest
central expectation.

### Outcomes of NB-081--082 (2026-11-07)

Session-shift augmentation (NB-082) fails on both scopes and is closed. Causal
AdaBN (NB-081) fails its pre-declared LOSO gate (`+0.0050`, 4/8) but is the
first mechanism that materially helps known participants' later sessions:
`+0.0348` (3/4) for the Shallow pair and `+0.0445` (4/4; P04 s3 `+0.105`) for
hybrid H with AdaBN applied to the NB-079 sh/sha/shB/shBa checkpoints, with no
LOSO cost. Because the sealed test is half known later sessions, this is worth
more than its LOSO number. Next: NB-083, AdaBN on every BatchNorm net in H with
the LOSO nets retrained so the whole blend is scored, under a combined gate
pre-declared before running (LOSO >= H - 0.01, known mean >= H + 0.02 with
>= 3/4). If it passes, re-package NB-074 with AdaBN inside `predict`
(inference-only change; the fitted nets are unchanged).

### Outcomes of NB-083--084 (2026-11-07)

NB-083 passes the combined gate: hybrid H with causal AdaBN on all BatchNorm
nets is `-0.0090` on LOSO (bound `-0.01`) and `+0.0386` on the P04/P10 later
sessions (3/4). NB-084 re-packages NB-074 with AdaBN inside `predict`
(`submissions/NB-084-hybrid-adabn.zip`, weights unchanged, local checks pass).
It is the new leading candidate; submitting it is the user's call. The LOSO
margin is thin, so the next session-shift work should look for a mechanism that
also helps unseen participants. Candidates: (1) AdaBN plus causal re-estimation
of the log-power feature scale before the linear head (the pooled log band
power is what drifts); (2) a longer-memory alignment prior that adapts n0 to the
observed drift; (3) external MI pretraining. Expected sealed range for NB-084:
0.70--0.76.

### NB-084 leaderboard (2026-11-07): a sealed score

NB-084 scored `0.737` on the SEALED leaderboard (rank 55; leader `0.838`;
NB-069 `0.683` and the first submission `0.64` were sealed too, since the
warm-up closed 2026-11-01). The sealed phase runs to 2026-11-21 23:59 CET with
5 submissions per team in total and 1 per day; 3 are used. The score matches
the pre-registered 0.70--0.76 expectation, so the LOSO + P04/P10 protocol is
calibrated for the sealed split. The gap to the leaders is 0.10. NB-084 is the
submission of record. The next levers,
unchanged: inference-only crop ensembling under the combined gate, external
same-task pretraining for the weak-subject floor, then constrained label-free
session adaptation.

### Outcomes of NB-085--086 (2026-11-07)

NB-085 locates the NB-084 loss: subject-specific class collapse (P04 class 1,
P10 class 0), with predicted class frequencies skewed against balanced cues
and an oracle constant-bias bound of +0.049 LOSO / +0.076 known. Context and
within-session drift are not the story. NB-086 tests label-free causal
class-prior equalisation on the fused probabilities (pre-declared raw,
gamma 1, n0 30): `+0.0137` LOSO (6/8) and `+0.0309` on P04/P10 later sessions
(4/4); the combined gate passes and all 18 grid variants are positive on both
scopes. Next: NB-087 re-packages NB-084 with the equalisation inside
`predict` (inference-only; weights unchanged), verified by parity against the
offline implementation and the official-stream replay. Crop ensembling
(inference-only) and the causal rescaling of the covariance / log-power
features remain the next levers; external pretraining is the long branch.
Expected sealed range for NB-087: 0.74--0.78.

### NB-087 package (2026-11-07)

NB-084 is re-packaged with the NB-086 equalisation inside `predict`
(`submissions/NB-087-hybrid-adabn-prior.zip`; weights unchanged; parity,
batching, reset and deep-copy checks pass; official-stream replay runs
end-to-end). New leading candidate; submitting it is the user's call. Next
levers: crop ensembling (inference-only, could be folded into the same package
before submission), causal rescaling of the covariance / log-power features,
external pretraining.

### NB-087 held; NB-088 opened (2026-11-07)

NB-087 is held, not submitted: a few-point development gain is too marginal
for one of the two remaining sealed slots. The top sealed entry runs 2.4x
longer than NB-084 (1022 s vs 429 s), consistent with per-window gradient
adaptation or a heavier backbone. NB-088 tests causal TENT-style entropy
minimisation on the BatchNorm affine parameters on top of AdaBN and the
equalisation, pre-declared primary entdiv lr 1e-3, combined gate against the
NB-087 configuration. External pretraining remains the parallel long branch.

### Outcome of NB-088 (2026-11-08)

Causal TENT-style entropy minimisation on the BatchNorm affine parameters
fails the combined gate against the NB-087 configuration: primary entdiv
lr 1e-3 is `-0.0032` LOSO (4/8) and `-0.0211` known (0/4). The effect is
monotone in learning rate (3e-4 neutral, 3e-3 `-0.03` / `-0.07`) and the
diversity term does not rescue it. Closed: test-time adaptation beyond
statistics (AdaBN) and a class bias (equalisation) overfits about 190 windows
per session. NB-087 stays the held base. Remaining levers, re-ordered:
(1) external same-task pretraining or a foundation backbone, the most likely
explanation of the leader's 2.4x compute and the only lever with a plausible
+0.05; (2) crop ensembling (inference-only, cheap, small); (3) causal
rescaling of the covariance / log-power features.

### NB-089 plan (2026-11-08)

External same-task data for the unseen half. BNCI 2015-004 (Scherer et al.
2015; 9 subjects, two sessions, 30 channels) is the only open set with all
three PROTEUS tasks (word association, mental subtraction, hand MI) and loads
through the installed NeuralFetch / MOABB stack. Plan: Phase 0 user checks
(external-data rule, CC-BY-NC-ND licence, install MOABB); Phase A cache build
with the exact PROTEUS chain and spherical-spline mapping onto the 41 channels,
with a pre-declared feasibility check (within-dataset LOSO >= 0.40); Phase B
joint training of the six BatchNorm families with external subjects as extra
balanced groups, scored as the NB-087 package runs; gate LOSO >= +0.02 (5/8)
and known >= -0.01. Phase C (NB-090) refits weights only, so inference cost is
unchanged. See `experiments/configs/NB-089-external-mental-task-data.md`.

### Outcome of NB-089a (2026-11-08)

The external cache is built and passes its pre-declared feasibility check.
The MNE re-implementation of the competition chain reproduces the cached
PROTEUS windows exactly (correlation 1.0000), so BNCI 2015-004 is processed
identically. 2130 windows (710 per class, 18 sessions); 19 of 41 channels
measured, 22 interpolated. Within-BNCI leave-one-subject-out with the balanced
causal covariance pipeline: 0.4656 (chance 0.333, bar 0.40). Next: Phase B,
joint training of the six BatchNorm families with the external subjects as
extra balanced groups, under the pre-declared gate.

### Outcome of NB-100 (2026-11-13)

Per-run urn prior on the NB-087 output, nominal run schedule: LOSO +0.0025
(5/8), known +0.0106 (3/4); gate failed. Under the pre-declared stop rule, step
b (true boundaries) clears the known bar (+0.021, 3/4) but not the LOSO bar
(+0.007), so a run-boundary detector is the only follow-up. It is not built:
its ceiling is step b, which gains only about +0.004 LOSO over the nominal
schedule. NB-087 remains the held base. Next: NB-101 / NB-102 (phase
connectivity and time-delay covariance branches, shared feature cache).

### Outcome of NB-101 (2026-11-13)

Phase-locking branch (Re P, covbal pipeline) as a fourth fusion member: LOSO
-0.0002 (4/8), known +0.0051 (2/4); gate failed. Alone 0.492 LOSO (covbal
0.551). The 82 x 82 Re/Im sensitivity variant is not run: it cannot be
promoted and the primary shows no signal. NB-087 remains the held base. Next:
NB-102 (time-delay covariance), whose features the shared cache already builds.

### Outcome of NB-102 and the NB-100 to NB-102 block (2026-11-13)

NB-102 time-delay covariance as a fourth fusion member: LOSO +0.0054 (5/8),
known +0.0091 (3/4); gate failed. The branch alone beats covbal alone (LOSO
+0.029, 6/8; known +0.055, 4/4), the first such feature since NB-065. The
0.2 / 0.2 sensitivity fusion reaches +0.008 / +0.020 (4/4), just short of
gate B, and cannot be promoted. All three handover experiments (NB-100, NB-101,
NB-102) failed; NB-087 remains the best candidate. A possible follow-up, not
built: replace covbal with the delay branch (0.4 delay + 0.1 ms + 0.5 nets),
pre-declared, with a re-fit at a different C as the confirmation. It was
chosen after seeing these units, so even a pass would be weak evidence.

### Outcome of NB-103 (2026-11-13)

Swapping covbal for the NB-102 delay branch (weights unchanged) passes gate B:
LOSO +0.0066 (6/8), known +0.0225 (4/4); the pre-declared confirmation re-fit
at C 3e-4 also passes (+0.0066 / +0.0238, 3/4). It is the first pass since
NB-087. It is post hoc and small for new participants, so it goes to the user
as a packaging decision. A package would carry the 82 x 82 delay features in
`submission.py` with a causal per-session reference and `reset_state()`, and
must pass the NB-087 verification and the official replay.

### Outcome of NB-104 (2026-11-14)

Order-3 delay embedding in place of covbal passes gate B vs NB-087 (LOSO
+0.0105, 6/8; known +0.0315, 4/4) but misses the pre-declared selection bar vs
NB-103 (LOSO +0.0039 < +0.005; known +0.009). By the rule NB-103 stays the
package candidate; NB-104 is recorded as a near-equivalent alternative. The
packaging decision is the user's.

### NB-105 sealed result (2026-11-14)

The NB-103 package (NB-105) scores 0.752 sealed (rank 102; NB-084 0.734). That
matches development, but the gap to the top 5 (about 0.82) is still about 0.07,
and seven days remain. 4 of 7 submissions are used, so 3 remain (one per day).
Incremental fusion and decision-layer changes are worth about +0.01 each. The
next direction is under review.

### Next: NB-106 and NB-107 (2026-11-14)

A Fable review concluded that the gap is in the representation. Even with true
labels, per-session adaptation adds at most +0.075, so more adaptation or fusion
tuning cannot reach the top 10. Two tests follow, both against NB-103:
- NB-107, a pretrained REVE backbone under the current protocol (frozen probe
  plus an LP-FT fine-tune, staged on S1, S4 and known). It is the only lever with
  a plausible +0.03 or more.
- NB-106, a signed low-frequency time-domain branch, the one information source
  not yet tested. It is cheap, and probably worth nothing.
Development gains over-predict sealed gains (a gate B pass is worth roughly its
LOSO gain), so slots are held until something clears gate A, with one slot kept
for a final package by Nov 20. The user chooses the run order.

### Outcome of NB-106 (2026-11-15)

The signed low-frequency branch FAILED: 0.459 alone (precondition 0.50); as a
member, LOSO +0.005 and known -0.006 vs NB-103. Starting the band at 1 Hz gives
0.389, so evoked or time-locked content is not the missing source. NB-107
(REVE) is next; NB-103 remains the submitted best.

### Outcome of NB-107 (2026-11-15)

Pretrained REVE FAILED at stage 1. Fine-tuned REVE alone scored 0.491 over S1,
S4 and the known sessions; as a member it scored -0.022 vs NB-103 and -0.043 on
the known sessions (0/4). The frozen probes failed as well. Both
representation-level levers from the Fable review are closed. NB-103 (sealed
0.752) remains the best submitted model; the only candidate with a passed gate
is NB-104 (order-3 delay: LOSO +0.0105, known +0.0315 vs NB-087). Six days and 3
slots remain.

### Outcome of NB-108 (2026-11-15)

The REVE rescue (causal-aligned input, causal per-session BN head, light
fine-tune, 2 seeds; designed with Fable after NB-107) FAILED stage 1: alone
0.526 (< 0.58), member -0.026 vs NB-103 (0/6), known -0.035 (0/4). The adaptive
head lifted REVE alone by about 0.03 but its errors overlap NB-103's wins. The
REVE route is closed. NB-103 (sealed 0.752) remains the best submitted model;
NB-104 packaging remains the only gated candidate. Six days and 3 slots remain.

### Next: NB-109 and NB-110 (2026-11-16)

A second Fable review concluded that a large gain is unlikely (about 5%) and
that unused slots are worth nothing after Nov 21. Two steps follow:
- NB-110, package NB-104 (order-3 delay) and submit it once it verifies; about
  60% to beat 0.752 sealed, by +0.003 to +0.01.
- NB-109, a causal per-session re-stretch of the delay branch (one scalar per
  band); the "stretch step" listed here several times but never run. If it
  passes and confirms, it goes into the NB-110 package.
Risks to keep in mind: the slot count is unclear (5 or 7), the known gate rests
on two participants, and sealed sessions may be shorter or unbalanced.

### Outcome of NB-109 (2026-11-17)

The delay-branch stretch FAILED its stop rule (known, branch alone +0.0003,
1/4). The NB-104 swap reproduced (+0.004 / +0.009 vs NB-103). NB-110 (NB-104
package, no stretch) goes ahead as the consolidation submission.

### NB-110 built; next NB-111 (2026-11-17)

NB-110 (NB-104 package) passed every check and the official replay; the ZIP is
built and held. NB-111 tests the one untried lever with a mechanism for the
known half: weighting training subjects by how much the session's raw
covariance resembles them, so a known participant's own first session counts
more. About 5% to pass; the reference is now the NB-110 candidate.

### Outcome of NB-111 (2026-11-17)

FAILED stage 1: known member vs NB-104 swap3 +0.0013 (1/4); own subject
top-weighted in 2/4 streams (P10 yes, P04 no). Closed. NB-110 (built, ZIP held)
remains the candidate.

### Fable's final set; NB-112 and NB-113 (2026-11-17)

Fable (third review) found no evaluation mismatch and recommends submitting
NB-110 when 2+ slots remain, then cheap add-ons: NB-112 urn (gate fail, spare-slot
bar met: +0.0025 / +0.0068), NB-113 audit (weak anti-repeat cue order; first-30
deficit -0.035 / -0.071), NB-114 single-channel fault stress test, NB-115
delay-head temperature.

### NB-114 and NB-116 (2026-11-17)

The NB-110 package tolerates single-electrode faults (cost <= 0.004), so no
guard. NB-116 (NB-110 + per-run urn) is built and verified as a spare-slot
candidate: same weights, +0.0025 / +0.0068 in development.

NB-116 official replay ran cleanly (in-sample 1.000). ZIP:
submissions/NB-104-delay3-urn-adabn-prior.zip, sha256
AAA08B8485AA9802B51572547810F974E059C87F1BC5A7986026D6684C827AAB. Held.

### NB-115 and NB-117 (2026-11-17)

Both failed their gates. Post hoc, tempering delay3 helps the urn variant
(+0.0027 / +0.0076, 4/4 known); not pre-declared.

### NB-116b built (2026-11-17)

NB-116 plus a delay3 temperature (T 1.486), chosen post hoc from NB-115. Packaged
setting vs NB-116: +0.0036 LOSO (3/8 up), +0.0076 known (4/4). Verified, replay
ok, ZIP held (sha256 A17581EB4ECDD6F7...). Submission order if 3 slots: NB-110, NB-116,
NB-116b; the user decides.

### NB-118 and NB-119 (2026-11-17)

Both failed. The decision layer is exhausted on the current stack; the three
built ZIPs (NB-110, NB-116, NB-116b) stand.

### Target 0.80 and NB-120 (2026-11-17)

The user asked to aim for 0.80. Best estimate is about 0.76 (NB-116b); no lever
since NB-087 has added more than +0.02, and the true-label adaptation ceiling is
+0.075, so 0.80 is unlikely before Nov 21. The official streaming evaluator gives
no label feedback (checked). The one remaining representation step with a trend,
order-4 delay (NB-120), is queued for when RAM is free. Nothing submitted yet
(user).

### Outcome of NB-120 (2026-11-17)

FAILED: order-4 delay adds nothing in the fusion (-0.0006 / -0.0001 vs NB-110).
The three built ZIPs (NB-110, NB-116, NB-116b) stand; nothing submitted yet.

### Outcome of NB-121 (2026-11-17)

FAILED: a delay-embedded ShallowNet as a 7th family gives +0.0049 LOSO but -0.0091
known (0/4). The three built ZIPs stand.

### Fable review, 2026-11-18

Verdict: nothing worth a slot-changing experiment; the trade-off is not one
mechanism and no label-free dispatch signal exists. Suggested submission order:
NB-116b, then NB-110, then NB-116 only if NB-116b < NB-110. Check whether the
final ranking uses the best or the last submission.

### Outcome of NB-122 (2026-11-18)

Subject-ID dispatch FAILED stage 1 (P04 0/16; saturated posteriors). Closed.

NB-123 (2026-11-18): shD in place of ms FAILED. The three built ZIPs stand.

### NB-124 and NB-125 (2026-11-19)

NB-124: the urn step confirms at C 3e-4 (+0.0048 / +0.0135, 4/4 known); the
NB-116b temperature step does not (-0.0005 / -0.0068, 0/4). Lead candidate is now
NB-116; suggested order NB-116, then NB-110, NB-116b last if at all. NB-125
(signed-waveform net) FAILED (+0.0028 / -0.0001).

### NB-126 and NB-127 (2026-11-19)

Half-window delay3 FAILED both as an average with d3 (+0.0049 / -0.0025 vs NB-116) and as a swap
(+0.0073 / -0.0126), although alone it beats d3 by +0.059 LOSO (8/8). NB-116 stays the lead.

NB-128 (2026-11-19): quarter-window delay3 FAILED (-0.0019 / -0.0075 vs NB-116). Time-course direction closed; NB-116 stays the lead.

### Fable review 2026-11-19 and NB-129

Fable proposed (A) up-weighting P04/P10 in training, (B) per-session member re-fusion, (C) an SPD net (TSMNet) member,
(D) external MI pretraining (not recommended). B's true-label bound (NB-129) loses to NB-116: closed. A is
deprioritised: sealed known cells come from all ten public participants, so P04/P10 weighting reaches few cells.
User submitting NB-116 (2026-11-19).

NB-116 sealed (2026-11-19): 0.753 (NB-105 0.752). Dev increments of +0.005-0.015 do not transfer; only large steps matter.

NB-130 (2026-11-19): SPD net member FAILED (precondition not met; +0.0032 / +0.0026). Research: top 10 at 0.834-0.859, no public method; gap likely in known-participant cells.

NB-131 (2026-11-19): known-participant invariance hypothesis CLOSED; every invariance step also helps the known units.

NB-132 (2026-11-19): LEACE subject erasure FAILED, no effect (redundant with per-session re-centering).

NB-133 (2026-11-19): per-interface adaptation CLOSED at stage 0 (oracle loses; interface not detectable, AUC 0.58).

NB-134 (2026-11-19): label-shift re-centering oracle CLOSED (+0.004 ceiling with true labels).

NB-135 (2026-11-19): research round on the leaders' gap: no new lever; cue order random.

NB-137 (2026-11-19): SUB-WORD is the weak pair; nets-ratio split FAILED (-0.010 / -0.045).

NB-136 (2026-11-19): rest-class nets FAILED (-0.001 / -0.003).

NB-138 (2026-11-19): SUB-vs-WORD binary expert FAILED (+0.004 / -0.007); pair line closed.

NB-139 (2026-11-20): non-covariance spectral-shape / complexity features FAILED (+0.0004 / -0.0053); SUB/WORD feature line closed.

NB-140 (2026-11-20): 13 narrow-band covariance member FAILED (-0.0026 / -0.0077).

NB-141 (2026-11-20): sealed order is no longer chronological (official page). On shuffled streams the urn loses (-0.0034 LOSO); NB-110 is the safer package; future dev scoring should use shuffled streams. Next (Fable): class-mean EM in a discriminant subspace; smaller n0 cold start.

NB-142 (2026-11-20): label-free class-mean EM FAILED (-0.0196 / -0.0239); oracle shows per-session class-mean drift, EM cannot recover it.

NB-143 (2026-11-20): smaller delay3 n0 on shuffled streams FAILED in fusion (+0.0013 / +0.0050); d3 alone improves.

NB-144 (2026-11-20): nets cold-start n0 on shuffled streams FAILED (-0.0013 / +0.0133). NB-145: self-gated order filter FAILED (not separable from chance agreement). Fable's four ideas are all closed.

NB-146 (2026-11-20): longer training / cosine + label smoothing for the Shallow nets FAILED (+0.0006 / +0.0026); plateau from 45 epochs.

NB-147 (2026-11-21): teacher-steered class-mean tracking FAILED (-0.0165 / -0.0134). Remaining final-day option: NB-110 with n0 10 priors (Fable option 2).

NB-110 sealed (2026-11-21): 0.753, equal to NB-116 (urn neutral on sealed). NB-148 (n0 10 priors) built and verified as the final-day candidate; ZIP ready, submission is the user's call.

NB-148 sealed (2026-11-21): 0.756, best score; all 7 sealed submissions used. Sealed phase closes 2026-11-21 23:59 CET.

NB-149 / NB-150 (2026-11-21, after sealed close-out): within-session kNN propagation FAILED (-0.0094 / -0.0264) and balanced session clustering FAILED (-0.0970 / -0.1376). Neighbour purity 0.49 / 0.41 is too low. Dev-only; no slots remain.

### Fable review, 2026-11-21 (final day)

No remaining lever changes the standing with zero slots; with slots, only steps far outside dev noise matter.
Top hypotheses for the gap to the ~0.84 top-10 cluster, none testable before the deadline:
1. Foundation-model fine-tuning was under-tested (most likely). The tight cluster suggests a shared tool; REVE ships
   with NeuralBench. Our REVE tests (NB-107/108) were one light LP-FT recipe each; fine-tuned REVE alone (0.491)
   was below our own ShallowNet, which points at the recipe, not the model. The true-label adaptation ceiling is
   +0.075, so the gap is not in the decision layer, where NB-085 to NB-150 was mostly spent.
2. The gates were too blunt. LOSO fold SD 0.10-0.13 vs judged effects of 0.005-0.015; known = 4 units from two
   participants; ideas tested only as fixed-weight fusion members (NB-126 half-window d3 +0.059 alone, rejected in
   fusion; NB-095 refit). The protocol predicted sealed levels well; it could not see small steps.
3. Known-participant cells are under-exploited (weakest on repo evidence: NB-122, NB-129, NB-131).
After the deadline: split sealed 0.756 into known / new cells (settles 3); reproduce the winners' backbone and add
our causal adaptation stack (tests 1); refit fusion weights for strong-alone members (tests 2).
Process lessons: spend early sealed slots as measurements; budget a foundation-model fine-tuning sweep in week one;
stop gating on effects below fold noise.

### Extra sealed slots, 2026-11-21: NB-151 to NB-153

The organisers opened extra sealed slots (user); the deadline stays 23:59 CET and the GPU has room for 2-3 runs.
Best score counts, so a slot only needs a variant not expected to be worse than NB-148. Plan
(`experiments/configs/NB-151-153-final-day-variants.md`):
1. delay3 prior n0 5 (nets / alignment stay 10): the cold-start direction is the only one that transferred
   (+0.003 sealed); d3 alone gains further at 5 (NB-143). Inference-side; the package refit is CPU only.
2. A second net set: 18 session-BN nets (NB-093 recipe) final-fitted on all public data (NB-152, GPU) and averaged
   with the 24 packaged nets through an appended two-set wrapper (NB-153), as NB-094 (+0.003 / +0.004).
NB-151 scores both and their combination on shuffled dev streams against the NB-148 configuration, with a
pre-declared spare-slot bar (LOSO and known each >= -0.002, sum >= +0.006). Expected sealed effect +0.001 to +0.005.
REVE is not attempted: 2-3 runs cannot fix a fine-tuning recipe that failed twice.

NB-151 (2026-11-21): no final-day variant passed the spare-slot bar (d3 n0 5 +0.0033 / -0.0030; 36 nets +0.0034 / -0.0054; both +0.0021 / -0.0028). LOSO gains, known losses. NB-152 / NB-153 not run; NB-148 stays final.

NB-154 (2026-11-21): REVE fine-tuning sweep FAILED at stage 1. Best R4 (LoRA + causal alignment + causal session BN) alone 0.617, member -0.0043 (3/6), known -0.0080. Fable hypothesis 1 tested and not supported at this data size; NB-148 stays final.

NB-154 post hoc stage 2 (2026-11-21): R4 on all units, 2 seeds: member LOSO +0.0166 (6/8), known -0.0039 (2/4); gate A misses by 0.003. Largest LOSO gain since NB-103; first REVE result worth a confirmation. Not confirmed, not in the NB-148 configuration, no package.

NB-155 (2026-11-21): R4 confirmed with fresh seeds (gate A PASS, LOSO +0.0242) and holds in the NB-148 configuration (+0.0159 / -0.0045). Proceeding to an NB-148 + R4 package (user approved).

NB-156 (2026-11-21): NB-148 + REVE R4 package built and verified (ZIP sha256 C51ADFE7...; estimate 980 s). Ready for the user to submit; expected sealed effect about +0.003.

NB-156 SEALED (2026-11-21): 0.775 (944 s), +0.019 over NB-148 0.756; best and final track-2 score (last slot used). REVE R4 member gain transferred in full rather than at 1/6.
