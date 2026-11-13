# Handover plan: NB-100, NB-101, NB-102

Written 2026-11-12 for an agent picking this up with no prior context. Read all
of it before writing code. Run order: NB-100 first, then NB-101 and NB-102
(which share one feature-cache script).

## 1. Situation

- Competition: Track 2 (BCI decoding), sealed phase ends 2026-11-21 23:59 CET.
  Three cued mental commands, one `(1, 41, 480)` EEG window per `predict` call
  (4 s at 120 Hz), no participant / session / run metadata. The model may adapt
  within a session without labels; state resets per session.
- Sealed test: about half later sessions of public participants, half new
  participants. Metric: balanced accuracy averaged over stream x context cells.
- Submission of record: NB-084, sealed 0.734. 10th place is 0.813, leader 0.846.
- Best development configuration: **NB-087** = hybrid fusion
  `H = 0.4 covbal + 0.1 ms/msa + 0.5 nets` (nets with causal AdaBN, n0 30),
  followed by causal class-prior equalisation (gamma 1, n0 30, raw). Packaged,
  not submitted. Every experiment below is scored against NB-087.
- NB-088 to NB-099 all failed their gates; each lever was worth about +-0.01.
  Full history: `docs/00-experiment-results-index.md`,
  `docs/05-experiment-learnings.md`, `experiments/direction.md`.

The three experiments here are the remaining untried ideas. Honest expectation:
+0.01 to +0.03 each at best. None is expected to reach the top 10 alone. Report
negative results plainly; do not tune to rescue a failed gate.

## 2. Working rules (the user's standing instructions)

1. **Do not run experiment or test scripts yourself.** Write the script, give
   the exact PowerShell commands, and let the user run them; then read the
   result files. Read-only metadata peeks and `py_compile` are fine.
2. Every script must be resumable (skip finished units), write outputs
   atomically (temp file, then `os.replace`), and stay light on memory. State
   the expected RAM and runtime in the config; tell the user to check free RAM
   before launching. Commands start with
   `Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue`.
3. Naming: `scripts/run_nbXXX_<slug>.py`, `experiments/configs/NB-XXX-<slug>.md`,
   outputs under the git-ignored `tracks/bci_decoding/outputs/NB-XXX/`.
4. Records after each result: one new row in `experiments/ledger.csv` (20
   columns; append only, never rewrite older rows), a row in
   `docs/00-experiment-results-index.md`, and entries in
   `docs/05-experiment-learnings.md`, `experiments/direction.md`,
   `experiments/plan.md` (that file is cp1252-encoded).
5. Pre-declare the primary variant and the gate in the config **before** the
   user runs anything. Other variants are sensitivity only and cannot be
   promoted.
6. Do not build a submission ZIP unless the user says the result is
   submission-worthy. Do not commit or push unless asked; if asked, the remote
   is `workspace`, never `origin`.
7. The public test split must not select anything. Selection is on the LOSO
   folds and the P04/P10 later sessions only.

## 3. Shared evaluation protocol

Reuse the existing code; do not re-implement it.

- `scripts/run_nb085_cell_diagnostic.py::units()` yields
  `(scope, unit, y, stream, context, run, branches)` in acquisition order for
  the 8 LOSO folds (`S0, S1, S2, S4, S5, S6, S7, S9`) and the 4 known sessions
  (`P04 s2`, `P04 s3`, `P10 s2`, `P10 s3`; streams 4, 5, 12, 13). `branches`
  holds the saved probabilities `covbal`, `ms`, `nets`, and `H`.
- `scripts/run_nb086_causal_prior_equalisation.py::equalise(p, stream, 1.0, 30, False)`
  turns `H` into the NB-087 output.
- `scripts/run_nb040_robust_session_reference_cv.py::cell_mean(y, pred, stream, context)`
  is the official metric.
- `scripts/run_nb095_causal_pseudolabel_covbal.py` has `JOBS`, `KNOWN`, and
  `load(splits)` (covariance cache in the same window order as `units()`), and
  shows how the covbal head is fitted for a unit. Assert `y` equality against
  `units()` exactly as that script does.
- `scripts/run_nb098a_stack_score.py` is the template for scoring variants
  from saved outputs and printing the gate.

**Gate (paired per unit, reference NB-087; pass if either holds):**

- A: LOSO mean >= ref + 0.02 with >= 5/8 folds up, and known mean >= ref - 0.01
- B: LOSO mean >= ref - 0.01, and known mean >= ref + 0.02 with >= 3/4 up

Print per-unit scores, mean delta, SE, and folds up for every variant, as
NB-098a does.

## 4. NB-100: per-run cue balance as a causal prior

### Why

A read-only look at the cached labels (`outputs/NB-036/oas_cov_run.npz`, 84
runs, 2655 cues) shows structure nobody has used:

- Every session is 6 runs. Runs 3 to 6 have exactly 30 cues, 10 per class.
  Runs 1 and 2 are nominally 36 cues, 12 per class; in most sessions one of
  them is short by 2 to 6 cues (31 to 34 kept, counts no longer equal).
  One exception: stream 13 has 36-cue runs at positions 5 and 6.
- Within a run the order is a random permutation: no block-of-3 structure, no
  sequence repeated across runs, P(repeat) 0.29.
- Guessing "least-seen class so far in this run" from the **true** history
  scores 0.459 (chance 0.333).

NB-086 and NB-092 only used balance over the whole stream, and NB-092's
non-causal whole-stream bound was about zero. A per-run constraint is six
times tighter and strongest at the end of each run, so it is a different test,
but the same result is a real possibility.

### Method

Model each run as an urn holding `n` cues of each class, drawn without
replacement. Implement an exact causal forward filter over the remaining-count
state `r = (r0, r1, r2)` (at most 13^3 states):

- start of run: all mass on `(n, n, n)`
- prior for window t given state: `P(y = k | r) = r_k / sum(r)`
- likelihood from the base classifier: `l_t(k) = p_t(k) ** (1 / tau)`
- output: `q_t(k)` proportional to `sum_r alpha(r) * P(k | r) * l_t(k)`
- update: move mass from `r` to `r - e_k` with the same weights; normalise
- if a run overruns its urn (`sum(r) = 0`), fall back to a uniform prior

The prediction at window t uses windows up to t only. State resets per stream.

Base probabilities `p_t`: the NB-087 output (primary), and `H` before
equalisation (sensitivity).

### Variants: a ladder from ceiling to deployable

| Step | History | Run boundaries | Purpose |
|---|---|---|---|
| a | true labels | true (`run` from `units()`) | ceiling; not deployable |
| b | filter's own posterior | true | value of the prior if boundaries were known |
| c | filter's own posterior | fixed nominal schedule from window position: 36, 36, 30, 30, 30, 30 | deployable |

For true boundaries use `n = 10` for 30-cue runs and `n = 12` otherwise. For
step c also report the schedule shifted by -3 and -6 windows (short early runs
are the norm), and the schedule applied to stream 13, which breaks it.

Pre-declared primary for the gate: **step c, nominal schedule, base = NB-087
output, tau = 1**. Sensitivity: tau 0.5 and 2; base `H`; shifted schedules.

### Stop rule

Step b is the decision point. If step b is below +0.015 LOSO and below +0.02
known, close NB-100 and do not refine step c. If step b clears that but step c
fails, record it and propose (do not build) a boundary detector as a follow-up.

### Cost

CPU, saved outputs only, well under a minute; no training. One script,
`scripts/run_nb100_run_urn_prior.py`, results in
`outputs/NB-100/results_nb100.csv`.

### Smoke tests to include in the script

- With `n` very large the filter returns the base probabilities (to 1e-6).
- Changing windows after t leaves outputs up to t bit-identical.
- Step a on a balanced 30-cue run predicts the last cue with probability 1.

### Compliance and the remaining risk

Checked against the organisers' FAQ
(`.personal-publish/codabench/pages/scientific_faq_bci.md`, "Streaming and
adaptation"): run and interface metadata "are not passed to the model", and
causal, label-free adaptation using the current and earlier windows of the
session is allowed. NB-100 uses only its own earlier outputs and a window
counter, with state reset per session, so it is within the rules as written.
The user has confirmed (2026-11-12) that a rule-compliant method may proceed.
The line in `docs/04-track2-compliance-checklist.md` about not relying on run
metadata is our own paraphrase and means metadata supplied to the model.

The remaining risk is practical: the sealed sessions may not follow the public
run layout (stream 13 already does not). State this in the config and report
the schedule-shift and stream-13 rows so the user can judge how much a wrong
layout costs.

## 5. Shared feature cache for NB-101 and NB-102

Both experiments build one SPD matrix per window per band and then reuse the
covbal pipeline unchanged, so they share a cache builder.

- Raw windows: `outputs/NB-053/raw_dev.npz` (train + val) and
  `outputs/NB-056/raw_all.npz` (train + val + test), keys `{split}_x` with
  `y, subject, record, stream, context, onset, run`. Join and order them with
  `run_nb053_temporal_covariance_pilot.py::load_joined` (dev) and
  `run_nb079_known_participant_specialists.py::load_all` (all splits), which
  assert the match against the covariance cache.
- Band filtering must match the existing covariance cache: per-window mean
  removal, `rfft`, the brick-wall band masks of
  `tracks/bci_decoding/solvers/filterbank_oas_logcov.py` (`band_masks`), then
  `irfft`. See `scripts/cache_oas_covariances.py` lines 60 to 75. Bands are the
  seven stored in the cache: 1-4, 4-8, 8-13, 13-20, 20-30, 30-45, 45-70 Hz.
- Sanity check to build in: recomputing the plain OAS covariance from the raw
  cache reproduces `{split}_cov` in `oas_cov_run.npz` (correlation > 0.9999).
  If it does not, stop and report; nothing downstream is trustworthy.
- Output: `outputs/NB-101/feat_{name}.npz` with arrays shaped
  `(N, 7, D, D)` float32 plus the metadata, in cache order. Build in chunks.

Downstream pipeline, identical to covbal (`run_nb065_diverse_fusion_cv.py::balanced_cov_prob`):
`log_cov_all` -> `featurize` (causal per-session re-centering with a source
reference; read `session_features` in `run_nb040_...py` to see exactly what it
does) -> standardise with training mean and SD -> `LogisticRegression(C=1e-3,
max_iter=500)` with `group_weights(subject)`. Per-unit train / held masks as in
`run_nb095_...py::run_unit`.

Save one npz per unit with the new branch's probabilities (resumable, atomic).

### Scoring, the same for both experiments

For each new branch `new`:

1. Alone, against `covbal` alone (cell-mean balanced accuracy per unit).
2. Error overlap against NB-087: fraction right where NB-087 is wrong, and
   wrong where it is right (as NB-099 reports).
3. **Primary (gate):** `equalise(0.3 covbal + 0.1 new + 0.1 ms + 0.5 nets)`
   against NB-087. `ms` in `branches` is already the ms/msa mean.
4. Sensitivity: `0.2 covbal + 0.2 new`; and, once both exist,
   `0.3 covbal + 0.05 NB-101 + 0.05 NB-102`.

Feasibility bar, pre-declared: if a branch alone is below 0.40 LOSO, report it
and stop that branch; still print the fusion row.

Two related branches are being tested against one gate, so a single pass is
weak evidence. A pass goes to the user for a decision, not to packaging.

## 6. NB-101: phase-connectivity branch

### Why

Every member of the fusion learns band power (covariance, Shallow-style nets,
filter-bank nets). The record says the blend is saturated on those inputs and
that the next gain needs new information. Phase coupling with amplitude removed
is a different signal, and mental subtraction and word association are
plausibly network tasks.

### Features

Per window and band, after the shared filtering:

1. Analytic signal by Hilbert transform (FFT method); drop 30 samples (0.25 s)
   at each end to limit edge effects.
2. Unit phasors `u = z / |z|`.
3. Complex phase-locking matrix `P = mean_t(u_t u_t^H)`, 41 x 41, Hermitian
   positive semi-definite with unit diagonal.
4. **Primary feature:** `Re(P)` (symmetric PSD), shrunk as
   `(1 - a) Re(P) + a I` with `a = 0.05`, so it is SPD and goes through the
   covbal pipeline unchanged.
5. Sensitivity: the real `82 x 82` embedding `[[Re P, -Im P], [Im P, Re P]]`
   with the same shrinkage, which adds the lagged (imaginary) coupling.

Pre-declared primary: `Re(P)`, all seven bands, a = 0.05.

### Cost

CPU. Features: 2655 windows x 7 bands of 41-channel FFTs, minutes. The primary
feature array is about 125 MB; the 82 x 82 variant about 0.5 GB, so compute
and consume it per unit rather than holding copies. Fits: 9 units with
6027-dimensional features (same size as covbal). Measure one fold first and
write the real timing into the config.

Script `scripts/run_nb101_phase_connectivity.py`, config
`experiments/configs/NB-101-phase-connectivity.md`.

## 7. NB-102: time-delay (augmented) covariance branch

### Why

The filter-bank covariance has no temporal structure inside a band. Stacking
each window with a delayed copy of itself gives a covariance whose off-diagonal
block holds lagged cross-channel coupling, weighted by amplitude. It is the
amplitude-weighted counterpart of NB-101's sensitivity variant, so the pair
separates "phase alone" from "lagged power".

### Features

Per window and band, after the shared filtering:

1. Build `[x(t); x(t + lag)]`, 82 channels by `480 - lag` samples.
2. OAS-shrunk covariance, 82 x 82, using the same estimator as the cache
   (`_oas_covariance` in the solver module).
3. Lag per band, pre-declared as a quarter period of the band centre at
   120 Hz, minimum 1 sample: 12, 5, 3, 2, 1, 1, 1 for the seven bands.

Then the unchanged covbal pipeline. Feature size 7 x 3403 = 23,821.

Pre-declared primary: embedding order 2 with the lags above. Sensitivity: lag
1 for all bands; bands 1 to 5 only.

### Cost

CPU, or GPU for `log_cov_all` / `featurize` if free (they pick it up
automatically). The 82 x 82 array is about 0.5 GB as float32 and the tangent
features about 0.5 GB as float64; process per unit. Expect several times the
covbal fit time. Measure one fold first.

Script `scripts/run_nb102_delay_covariance.py`, config
`experiments/configs/NB-102-delay-covariance.md`.

## 8. What to hand back to the user

For each experiment, in this order: the gate verdict against NB-087; the
per-unit table; what the result does to the plan. Then, across all three:

- If nothing passes: say so, record all three as closed, and note that NB-087
  remains the best candidate.
- If NB-100 step c passes: show the user what a wrong run layout costs (the
  shifted-schedule and stream-13 rows) alongside the gate result.
- If NB-101 or NB-102 passes: propose a confirmation (the other branch added,
  and a re-fit with a different `C`) before any package. Packaging then needs
  the feature code inside `submission.py` with a causal, per-session
  reference and a `reset_state()`; `docs/13-nb087-hybrid-adabn-prior-package.md`
  and `scripts/verify_nb087_package.py` show the checks a package must pass.

Submission slots: 3 of 7 used as of 2026-11-12 (1 per day, best score counts).
Whether to spend one is the user's call.
