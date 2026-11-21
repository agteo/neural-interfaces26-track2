# Experiment learnings

## What has worked

- CTNet improved the NeuralBench cross-subject proxy over EEGNet: three CTNet
  seeds averaged `0.35479` versus EEGNet's `0.31477`.
- A three-member CTNet ensemble reached `0.36700`; adding a fourth member and
  validation-score weighting both reduced that result.
- REVE was the strongest NeuralBench proxy family, with NB-018 at `0.39067`.
  Its seed variance was substantial, however, and uniform/validation-weighted
  three-member ensembles settled near `0.38551` rather than improving it.
- Under the actual public Benchopt stream contract, stateless channel-wise
  window normalization is a strong, simple baseline: NB-025 reached official
  cell-mean balanced accuracy `0.35090`.
- A fixed filter-bank log-covariance representation made the first substantial
  official-contract gain: NB-026 reached `0.41882` and the independent NB-027
  seed reached `0.43074` cell-mean balanced accuracy. The third unchanged
  seed, NB-028, reached `0.41574`. The three-seed mean is `0.42177` with
  sample standard deviation `0.00792`, `+0.07087` above NB-025.
- The supervised filter-bank CSP thesis did not transfer: NB-029 reached only
  `0.30880` cell-mean balanced accuracy, `-0.11297` below the FilterBankLogCov
  three-seed reference. Preserve full log-covariance features rather than
  projecting them into this small supervised CSP basis.
- Analytic per-window OAS covariance shrinkage is promising: NB-030 reached
  `0.42985`, `+0.00809` above the original three-seed reference. It changes
  only covariance estimation while retaining all log-covariance coordinates.
  NB-031 confirmed it at `0.43462`, and NB-032 reached `0.45245`. The OAS
  three-seed mean is `0.43898 ± 0.01191`, `+0.01721` over the original family;
  promote it as the new leading submission candidate.
- Fixed early/middle/late temporal covariance views failed: NB-033 reached
  `0.38825`, `-0.05073` below the full-window OAS mean. The shorter segments
  likely made covariance estimates noisier while expanding feature dimension;
  keep full-window covariance and close this branch.

## What did not work

- CTNet-to-EEGNet distillation (NB-007--012) did not beat ordinary EEGNet.
  Caching, lower KD weights, ensemble teachers, and feature losses did not
  change that conclusion.
- More CTNet ensemble members and validation-weighted CTNet logits did not
  improve the three-member ensemble.
- REVE checkpoint ensembling initially failed because the generic loader
  restored a backbone but not REVE's trained probe/LoRA wrapper. Full
  `BrainModule` restoration fixed that implementation issue; the valid
  ensemble still did not beat NB-018.
- A simple CTNet–REVE 50:50 probability fusion failed despite low prediction
  agreement. The validation oracle bound was high, but uncalibrated fusion is
  not a license for public-score tuning.
- NB-024 running within-session normalization scored `0.34018`, below the
  matched stateless NB-025 control (`0.35090`). Keep current-window
  normalization but close that running-statistic design.
- NB-029's one-vs-rest CSP projection removed too much useful information or
  was too unstable for this multiclass cross-subject setting. Its loss is large
  enough to close the branch without a second seed.

## Contract and engineering lessons

- NeuralBench's public split is a cross-subject research proxy; Benchopt's
  Track 2 cell-mean metric is the submission-facing validation path.
- `predict(X)` receives EEG only. Do not build subject/session dispatch,
  metadata-dependent models, or whole-recording test scalers.
- The Track 2 contract allows label-free causal adaptation only within a
  session, with a reset on every new session. It forbids future windows,
  labels, and state transfer across sessions.
- On Windows, use `TRACK2_DATA_DIR=C:\Users\alext\Documents\BCI\data` and
  `NEURALBENCH_EXTRACT_CPUS=1` for the Benchopt PROTEUS path. This avoids
  legacy long-path failures and cache-extraction races.
- Preserve weights, full local training state, exact configuration, package
  versions, and external-data disclosures for any candidate considered for
  sealed submission.

## Current decision

The OAS filter-bank log-covariance family is the leading official-contract
submission candidate. It is static, global, and submission-safe: no state,
metadata, or test-time fitting. Its three unchanged seeds consistently improve
on the original covariance estimator. Package NB-032, the strongest fully
reproducible single model, before considering a bounded ensemble.

The NB-027 single-model package was accepted by Codabench warm-up and reported
approximately `0.43` cell-mean balanced accuracy, consistent with the local
public validation. Treat that as an integration confirmation, not a signal for
additional warm-up score tuning.

The NB-032 OAS package was also submitted and reported approximately `0.45`,
consistent with its local `0.45245` public result. The active research branch
is one predeclared temporal multi-view OAS comparison (NB-033), not repeated
warm-up tuning or another unprincipled ensemble sweep.

## NB-034/035 LOSO CV findings (2026-11-01)

- LOSO CV over the 8 development subjects has fold SD of 0.10--0.13; the
  seed SD (0.012) understated real uncertainty. Config differences below
  ~0.03 are not resolvable with 8 folds.
- Logistic-regression C over 3e-4..0.1 changes LOSO by <0.01: the head is not
  under-regularized. Shrinkage LDA is no better. PCA to 64 components does not
  help (tangent loses ~0.03). Tangent space vs. log-Euclidean is not
  significant (paired +0.012, SE 0.024; best 0.4991 vs. 0.4868).
- Dropping the 45--70 Hz band is neutral; dropping 1--4 Hz hurts tangent.
- Public-test ranks of these configs disagree with LOSO (tangent LR: LOSO
  falls with C while public test rises), so the 2-subject public test is not
  a selector.
- Not tested: the deployed AdamW head under the same LOSO folds.
- See `experiments/configs/NB-034-035-convex-head-cv.md`. Head and geometry
  tuning is saturated; the next lever is shift handling (NB-036).

## NB-036 causal session re-centering (2026-11-01)

- Re-centering each window on a running, label-free, same-session reference
  (affine-invariant whitening, `n0 = 30` prior) raised LOSO cell-mean from
  `0.4868` to `0.5408` (paired `+0.054`, SE `0.015`, 7/8 folds). A static
  whitening reference gave only `+0.007`, so the gain comes from within-session
  adaptation. The non-causal whole-session oracle reached `0.5640`.
- Public test (never used for selection): `0.5058` vs. `0.4084` baseline.
- This is the first improvement larger than the fold noise; head, geometry
  and band changes (NB-034/035) were not. Shift handling, not model capacity, was
  the bottleneck.
- Caveat: sessions are class-balanced on the public data; centering assumes that.
- See `experiments/configs/NB-036-session-recentering.md`.

## Packaging hygiene (2026-11-01)

- `submissions/NB-032-oas-logcov/` was overwritten by the NB-033 training run
  (its `submission.py` is the temporal solver and imports a sibling module;
  `weights.pt` hash differs from the documented one). The uploaded ZIP
  (`DD90CF2D...`) is intact. Likely cause: `COMPET_SUBMISSION_DIR` still set from
  a local replay. Unset it before training and package into fresh folders.
- NB-037 (`experiments/configs/NB-037-session-recentered-solver.md`) packages the
  NB-036 primary; not yet run.

## NB-037 streamed solver (2026-11-01)

- The NB-036 primary, implemented as a self-contained `Solver` with
  `reset_state()`-cleared session state and a deterministic head, scored
  official cell-mean `0.515352` (8 cells; session mean `0.514627`). That is
  `+0.0629` over NB-032 (`0.4525`) and `+0.0764` over the OAS family mean
  (`0.4390`), and it matches NB-036's public-test `0.5058` to within noise, so the
  streamed path agrees with the CV path.
- It is seed-free (no seed spread), trained on the 6 train-split subjects only,
  and ran in about 15 s of Benchopt time.
- New leading submission candidate. Not yet locally replayed as a package or
  submitted to warm-up.
- See `experiments/configs/NB-037-session-recentered-solver.md`.

## NB-038 re-centering refinements (2026-11-01)

- `n0`, the 45--70 Hz band and head C all land within about 1.5 SE of the NB-037
  setting on LOSO. The pre-declared primary (`n0 = 10`, no 45--70 Hz) gained
  `+0.005` on 5/8 folds, below the `+0.02` / 6-of-8 bar: NB-037 stays.
- Smaller `n0` (`+0.010` to `+0.011`) is the only mildly consistent direction;
  dropping 45--70 Hz is neutral to negative; C is flat.
- Accuracy over the first 20 windows of a session is ~7 points lower than later
  (`0.44--0.47` vs. `0.51--0.53`), so the early-session prior is the part of the
  oracle gap worth attacking, not the knobs tested here.
- See `experiments/configs/NB-038-recentering-refinements.md`.

## NB-039a subject-count learning curve (2026-11-01)

- LOSO cell-mean rises with the number of training subjects: `0.457` (2),
  `0.494` (4), `0.534` (6), `0.541` (7). Each step up helped on the fold means,
  but the last (6 -> 7) was only `+0.007` (SE `0.005`), so the curve is flattening.
- Expect roughly `+0.01` to `+0.02` from fitting on 8 rather than 6 subjects
  (extrapolation, not a measurement). Subjects 2, 4 and 9 stay at or below `0.45`
  at every k.
- See `experiments/configs/NB-039-more-training-subjects.md`.

## NB-039b 8-subject model (2026-11-01)

- The offline fit reproduces the solver's weights (max difference `6.9e-8`), so
  retraining from cached covariances is trustworthy.
- Fit on 8 rather than 6 subjects, the model scored `0.505758` on the official
  stream versus NB-037's `0.515352` (`-0.0096`), against an LOSO-based
  expectation of `+0.01` to `+0.02`. Four test sessions cannot resolve that
  size of effect either way; NB-037 stays, and the all-10-subject fit was not
  run.
- Train accuracy is `1.0000` for both: the head separates the training windows,
  so cross-subject LOSO, not training accuracy, is the quantity to watch.

## NB-054 to NB-069: diversity beats tuning (2026-11-06)

- A weak but different learner helps: a multiscale temporal CNN (0.46 alone)
  added `+0.032` to causal covariance (NB-054); seeds, blend weights, logit
  centering, stacking, frequency-aware filters, embedding alignment and
  augmentation (NB-057--063) did not add beyond noise or failed the P10 guard.
- A Shallow-ConvNet-style net (square/log band power) is the strongest single
  learner: LOSO `0.585`, P10 `0.724`/`0.819`. Fused with balanced covariance
  and the multiscale ensemble it reached `0.6131` (NB-065, 8/8 folds); adding
  wide-Shallow and FBCNet-style nets reached `0.6318` (NB-067, 6/8) with P10
  unchanged (NB-066/068).
- Subject-balanced covariance LR adds only about `+0.003` in the fusion.
- Weak subjects (2, 4, 9) improve from ~0.40--0.43 to ~0.47--0.55 but stay far
  below the strong ones (0.7--0.8); the 0.80 target is not near on new subjects.
- Operational: a 12-net fit can be killed under low memory; the final-fit
  script now checkpoints each net.

## NB-070 to NB-077: alignment, regularisation, saturation (2026-11-06)

- Causal spatial whitening of raw windows (running same-session reference, n0=30)
  lifts the Shallow net from LOSO `0.5851` to `0.6293`, but alone it cost P10
  session 3 (`0.7934` vs `0.8338`). Keeping aligned and unaligned nets together
  (hybrid H) fixed that: LOSO `0.6719`, P10 `0.7670` / `0.8383`.
- The nets overfit (train accuracy about 1.0). Channel dropout plus noise lifted
  aligned Shallow by `+0.0246`; mixup and SWA only helped in an average. Adding
  those nets to the hybrid reached `0.6864` (`+0.0145`, just under the gate).
- Regularised wide-Shallow and FBCNet-style nets help alone but do not improve the
  blend (`0.6818`). The band-power ensemble is saturated near LOSO `0.67`--`0.69`.
- P10 is noisy: the same blend scored `0.8338` and `0.8086` on session 3 across two
  runs, so P10 is a no-collapse guard, not a fine ranking.
- Leaderboard: NB-069 scored `0.683` versus a first submission of `0.64`; LOSO gains
  on new subjects translate only partly. The warm-up score of an all-public fit is
  partly in-sample.
- Next gains need new information (confident within-session pseudo-label adaptation,
  external pretraining, or a leaderboard breakdown), not more members or regularisers.

## NB-079 and NB-080: known participants are not a free lunch (2026-11-07)

- Subject identity from static OAS log-covariance is 0.999 accurate within a
  session, but it does not survive the session shift: P04's later sessions are
  farther from P04 session 1 than from other participants (centroid distances
  61--63 vs 51--60), and P10's are only marginally closer to its own (48 / 57 vs
  59 / 62). Unseen participants sit at 42--56 from the nearest centroid, so no
  open-set threshold exists in this space, and a cumulative closed-set posterior
  saturates at 1.0 for anyone. Fingerprint-gated dispatch is closed.
- Fine-tuned specialists would help if dispatch were possible: +0.028 mean over
  the four known later sessions (4/4), mostly MI recall. The gain is modest.
- Hybrid H transfers unevenly to known participants' later sessions: P10
  0.75 / 0.84 but P04 0.57 / 0.47 (mental-subtraction recall 0.34 / 0.14). P10
  alone was an optimistic guard; use both P04 and P10 from now on. The sealed
  known half is not uniformly near 0.8.
- The P04 stream map (streams 3/4/5 = sessions 1/2/3) and the P10 map were
  validated by matching every run's label sequence to BIDS `trial_type` order.

## NB-081 and NB-082: AdaBN fixes session drift, augmentation does not (2026-11-07)

- Causal AdaBN (BatchNorm statistics = training statistics with weight 30 blended
  with the cumulative same-session statistics, reset per stream) is neutral on
  unseen participants (LOSO +0.005, 4/8) but lifts known participants' later
  sessions by +0.035 for the Shallow pair and +0.045 for hybrid H with AdaBN on
  sh/sha/shB/shBa (P04 session 3 +0.105). It targets the feature-scale drift
  that NB-080 exposed, is label-free, within-session and reset-safe.
- A LOSO-only promotion gate is the wrong instrument for session-shift fixes:
  they cannot show on LOSO by construction. Future session-shift experiments
  use a combined gate (LOSO not worse than -0.01, known-session mean +0.02, 3/4).
- Simulated session shift (random spatial mixing, time rolls) hurts slightly on
  both scopes. The nets already have those invariances from channel dropout.

## NB-083 and NB-084: AdaBN promoted under the combined gate (2026-11-07)

- With AdaBN on all six BatchNorm families, hybrid H loses 0.009 on LOSO (one
  subject accounts for most of it) and gains 0.039 on P04/P10 later sessions.
  The prior n0 (10, 30, 100) barely matters. Promoted under the pre-declared
  combined gate and packaged as NB-084 with NB-074's weights unchanged.
- Packaging lesson: AdaBN state must be carried per net and per BatchNorm layer
  and cleared in `reset_state()`; batched and one-window calls must agree
  (cumsum over the batch plus carried sums), which `verify_nb084_package.py`
  checks against the offline implementation.

## NB-084 leaderboard is a sealed score (2026-11-07)

- NB-084 scored 0.737, rank 55 (leader 0.838). The organisers' pages say the
  warm-up closed on 2026-11-01 and the sealed phase (private later sessions +
  new participants) runs 2026-11-05 to 2026-11-21. So 0.64, 0.683 and 0.737 are
  all sealed scores, and the development gates predicted the sealed direction
  three times running. 0.737 is inside the pre-registered 0.70--0.76 range.
- Proof the server data are private: the same package replayed through the
  organisers' streaming evaluator on the local public test participants scores
  0.9974 (in-sample). `scripts/replay_official_stream.py` now runs that full
  official-style replay locally (it loads the kit's `streaming.py` by path and
  keeps the repo's shimmed `nb_task`), which unblocks package replays.
- Robustness probe of NB-084 on public windows: noise up to 0.2 sd, 0.25 s
  shifts and half-sample interpolation cost nothing; volts instead of microvolts
  collapse the covariance branch (ridge 1e-4) to chance; CAR costs 0.10; channel
  reversal is fatal. The contract fixes microvolts and channel order, so none of
  these apply, but the covariance ridge is an avoidable fragility.
- Sealed quota: 5 submissions per team per track, 1 per day, best eligible score
  counts. Three are used; every remaining submission must pass the combined
  gate with margin.

## Where NB-084 loses, and prior equalisation (NB-085, NB-086; 2026-11-07)

- NB-085: the residual loss of H + AdaBN is subject-specific class collapse,
  not a context (Graz vs BrainHero) or a drift along the session. P04 loses
  class 1 (session 3 recall 0.16, predicted 5% of windows), P10 loses class 0
  as an unseen subject (recall 0.11--0.15). Mean predicted frequencies are
  0.33/0.29/0.38 (LOSO) and 0.29/0.28/0.43 (known) against balanced cues.
  An oracle per-cell constant bias would add +0.049 LOSO and +0.076 known.
- NB-086: a label-free causal estimate of that skew (running mean of fused
  probabilities with uniform prior n0 = 30, bias gamma = 1 times
  log(3 mean)) realises +0.014 LOSO (6/8) and +0.031 on P04/P10 later
  sessions (4/4). Every one of 18 grid variants (gamma 0.5--1.5, n0 10--100,
  open and closed loop) is positive on both scopes, so the effect is robust,
  not a tuned point. Closed-loop gamma 1.5 is +0.043 known but was not
  pre-declared and is not promoted from this run.
- Lesson: NB-058's failure was the base (single net, no alignment, no AdaBN)
  and the P10-only guard, not the idea. Decision-level prior matching helps
  both halves of the sealed mix and costs nothing at training time.
- NB-087 packaging: the equalisation is a 3-vector running sum applied after
  the fixed fusion, so it is inference-only and verified by applying the
  offline NB-086 function to the package's own fused probabilities. The
  official-stream replay needs the repo `.venv` (benchopt) and
  `TRACK2_DATA_DIR`; the system Python lacks benchopt.

## Gradient test-time adaptation fails on top of AdaBN + equalisation (NB-088; 2026-11-08)

- One Adam step per window on the BatchNorm weight and bias, minimising
  entropy (with or without a running-mean diversity term), never helps. The
  effect is monotone in learning rate: 3e-4 is neutral (+0.002 LOSO,
  +0.004 known), 1e-3 costs 0.003 / 0.021 (known 0/4), 3e-3 costs 0.03 / 0.07.
  The diversity term barely changes this, so the damage is not class collapse
  but confident drift of the affine parameters on about 190 noisy windows.
- The known later sessions, where AdaBN and equalisation helped most, are hurt
  most (P04 s3 0.596 to 0.550). The statistics-only and bias-only adaptations
  already take what is label-free and cheap; more adaptation capacity at test
  time hurts on this data size.
- Implication for the duration clue: the top entry's extra compute is more
  likely a heavier backbone or crops than per-window gradient adaptation.

## External data build (NB-089a; 2026-11-08)

- The competition chain is reproducible outside the kit: MNE notch (50/60 Hz
  multiples), band-pass 0.1-75 Hz at the recorded rate, resample to 120 Hz,
  microvolts, applied to the PROTEUS EDF in its channel order, reproduces the
  cached windows exactly (max correlation 1.0000 on 5/5 windows). Any external
  set processed with `chain()` in `run_nb089a_build_external_cache.py` is in
  the same format as the competition data.
- BNCI 2015-004: MOABB 1.7.2 downloads it from NEMAR (nm000144, about 190 MB
  per subject). MOABB's event is the trial start (cue at +3 s), its signal is
  in volts, and its class names are wrong; use the numeric codes (1 word,
  2 sub, 4 hand). 2130 windows, 710 per class, 18 sessions.
- Only 19 of 41 PROTEUS channels are measured; the rest are spherical-spline
  interpolated. Even so, the covariance pipeline separates the three tasks
  across BNCI subjects at 0.466 LOSO (0.36-0.58), so task signal survives the
  mapping; whether it transfers to PROTEUS is Phase B's question.

## Training-data changes hurt; balancing is exhausted (NB-089 to NB-092; 2026-11-08 to 11-10)

- NB-089: adding BNCI 2015-004 as nine more training subjects hurt both halves
  (LOSO -0.020, known -0.038; nets only -0.036 / -0.074). With 22 of 41
  channels interpolated, right-hand MI and a patient cohort, the external
  subjects pull the nets away from PROTEUS.
- NB-090: 3-s random crops with 5-crop averaging hurt LOSO (-0.024, 1/8) and
  helped the known half only a little (+0.011). The heads are LazyLinear sized
  to 480 samples, so cropping needs retraining.
- NB-091: every public cue lasts 8.0 s (84 runs, 2655 cues; feedback from
  cue + 3 s), but extra training windows at cue + 2/3/4 s hurt LOSO badly
  (nets only -0.051, 0/8). Later-trial windows are not the test distribution.
- Three training-data changes in a row hurt LOSO: more data of these kinds does
  not help the nets.
- NB-092: driving predicted class frequencies to uniform at a fixed point adds
  nothing over NB-086's single step (LOSO -0.004, known +0.004). Even
  non-causal whole-stream balancing reaches only -0.003 / +0.013, while the
  oracle per-cell bias is +0.031 / +0.040: the rest of the bias gap needs
  labels. Design note: uniform pseudo-counts cancel out of a balancing fixed
  point, so they do not regularise it.

## More nets add nothing; pseudo-labels work in feature space (NB-093 to NB-095b; 2026-11-10)

- NB-093: training with single-session batches (domain-specific BatchNorm) is
  neutral (LOSO -0.002, known -0.001): the first training change that did not
  hurt, but AdaBN at test already captures it. Without AdaBN it loses 0.012-0.025.
- NB-094: averaging the NB-083 and NB-093 nets (36 nets) gives +0.003 / +0.004,
  within noise. More nets of the same kind are exhausted.
- NB-095a: NB-087's confident predictions are fairly accurate overall (top 30%:
  0.84 LOSO, 0.88 known) but weakest exactly where help is needed (0.61-0.79 in
  S2, S4, S9, P04). Adapting class centres on the three fused probabilities
  fails even with true labels: the probability space is too small to adapt.
- NB-095b: in covbal's own 6027-dimensional tangent space, refitting the head
  on source plus a stream's labelled first half lifts the fused second half by
  +0.057 LOSO (8/8) with true labels and +0.013 (6/8) / known +0.020 with
  NB-087's own confident predictions as labels. Session adaptation needs the
  feature space, and the label gap (+0.04 to +0.06) is large enough to aim for.

## Causal pseudo-label refit: late gains on unseen subjects (NB-095, NB-096a; 2026-11-11)

- NB-095: refitting covbal's head every 10 windows on source plus the stream's
  confident NB-087 predictions failed the gate (W3: LOSO +0.008, known -0.006;
  W10: +0.013 / -0.012), but every unseen subject gained in the second half of
  its stream (W10 +0.033, 8/8). Relabelling with the adapted output is worst
  (known -0.030): self-confirmation.
- NB-096a: the harm is not wrong pseudo-labels (accuracy vs gain corr +0.15).
  It tracks class-skewed selection: confidence favours the easy class (up to
  0.66 of kept windows), and those streams lose 0.021 (corr -0.41). Early
  refits on 20-60 windows also hurt (LOSO second fifth -0.029); gains come
  after about 110 windows (+0.021, +0.027 in the last two fifths).
- Lesson: when cues are balanced, any self-training selection must be
  balanced too, and adaptation needs a minimum amount of session data.

## Label-free adaptation is capped by the model's own labels (NB-096 to NB-097b; 2026-11-11)

- NB-096: class-balanced pseudo-label selection removed NB-095's loss on known
  sessions (-0.012 to +0.003) but LOSO stayed near +0.01 in every variant.
- NB-097a: giving covbal more fusion weight than 0.40 hurts, adapted or not
  (0.5: -0.007; 0.6: -0.029 LOSO).
- NB-097b: fine-tuning the nets' final layer needs a strong anchor to its
  trained weights (L2-SP lam 1); weaker anchors or plain weight decay move the
  score by -0.046 on source data alone. With true session labels the nets gain
  +0.020 fused LOSO (8/8) and both branches together +0.075 (8/8); with the
  model's own confident predictions the nets gain nothing (-0.003) and covbal
  only +0.003 to +0.013 depending on the net set.
- Lesson: the session's own data holds a large gain, but self-training cannot
  reach it, because the confident windows teach the model what it already
  predicts. Further label-free adaptation is unlikely to add more than +0.01.

## Stacking and new architectures add nothing (NB-098a, NB-099; 2026-11-11 to 11-12)

- NB-098a: stacking the 36 nets with balanced covbal adaptation gave LOSO
  +0.008 (3/8), known +0.015 (2/4), no better than either part alone. Levers
  worth about +0.01 each do not add; they are within noise of each other.
- NB-099: IFNet and ATCNet (braindecode) as a seventh fusion member add +0.004
  and +0.002 LOSO. Alone they are far weaker than the NB-083 nets (IFNet
  -0.048, ATCNet -0.116) although their errors differ (about 9% of windows
  right where the nets are wrong). With 2,655 training windows, small,
  constrained models win; Deep4Net and EEGInceptionMI (larger) were not run.
- After the Nov 10 rerun NB-084 scores 0.734 sealed (was 0.737); the board top
  is 0.846, 5th 0.819. Twelve experiments since NB-087 moved development
  performance by at most about +-0.01; NB-087 remains the best package.

## Per-run cue balance is a small lever (NB-100; 2026-11-13)

- An exact urn filter (10 or 12 cues per class per run, drawn without
  replacement) on the NB-087 output, with run boundaries taken from a nominal
  36, 36, 30, 30, 30, 30 schedule, gives LOSO +0.003 (5/8) and known +0.011
  (3/4). Gate failed.
- With true run boundaries (not deployable) it gives LOSO +0.007 and known
  +0.021, so a run-boundary detector could add at most about +0.004 LOSO over
  the nominal schedule. Shifting the schedule 3 or 6 windows earlier (short
  first run) does as well as true boundaries on the known sessions.
- Feeding the true labels into the urn helps LOSO (+0.021, 6/8) but hurts on
  3 of the 4 known sessions (known +0.008). The likely reason, not yet checked:
  the fused, equalised probabilities are soft, so a sharp prior near the end of
  a run overrides correct predictions. Lowering tau would sharpen them, but that
  would be tuning after the gate.
- Lesson: balancing per run is about six times tighter than balancing over the
  whole stream, but it adds about as little (+0.01). Label-free use of cue
  balance looks exhausted at the stream and run level.

## Phase locking adds nothing to the fusion (NB-101; 2026-11-13)

- A branch on amplitude-free phase locking (real part of the 41 x 41 complex
  phase-locking matrix per band, through the unchanged covbal pipeline) scores
  0.492 LOSO alone, against 0.551 for covbal, so it carries real
  information (bar 0.40).
- In the fusion (0.3 covbal + 0.1 phase) it gives LOSO -0.000 (4/8), known
  +0.005 (2/4). It is right on about 9.5% of windows where NB-087 is wrong but
  wrong on 28-33% where NB-087 is right, so its new information is too
  weak to change fused decisions.
- Lesson: a different signal type is not enough. A branch also has to come
  close to the existing members on its own; at 0.06 below covbal it only adds
  noise.

## Lagged covariance beats covbal alone but not inside the fusion (NB-102; 2026-11-13)

- Stacking each band-limited window with a delayed copy (lags 12, 5, 3, 2, 1,
  1, 1 samples) and taking the 82 x 82 OAS covariance, through the unchanged
  covbal pipeline, scores 0.581 LOSO alone (covbal 0.551, 6/8 up) and 0.620
  known (covbal 0.565, 4/4). It is the first feature since NB-065 that beats
  covbal on its own.
- As a fourth member (0.3 covbal + 0.1 delay) it gives LOSO +0.005 (5/8),
  known +0.009 (3/4): gate failed. Moving more weight to it (0.2 / 0.2,
  sensitivity) gives +0.008 (6/8) / +0.020 (4/4), just short of gate B.
- It is wrong on 20% of windows where NB-087 is right (NB-101 was wrong on
  28-33%), and right on about 10% where NB-087 is wrong.
- Lesson: amplitude-weighted lagged coupling holds information that
  zero-lag covariance lacks; phase alone (NB-101) does not. The open question
  is whether the delay branch should replace covbal rather than be added to it.
  That would be a new, pre-declared experiment, chosen after seeing these
  units, so it would be weak evidence.

## Swapping covbal for the delay branch passes gate B (NB-103; 2026-11-13)

- With the NB-087 weights unchanged, putting the NB-102 time-delay covariance
  branch in place of covbal (0.4 delay + 0.1 ms + 0.5 nets, then prior
  equalisation) gives LOSO +0.007 (6/8) and known +0.023 (4/4). A re-fit at
  C 3e-4 gives +0.007 (6/8) / +0.024 (3/4). Both pass gate B; the first pass
  since NB-087.
- Most of the gain is on the known participants' later sessions (P04 +0.03 to
  +0.05). For new participants (LOSO) it is +0.007, within about 1.3 SE.
- Caveat: the swap was chosen after seeing the NB-102 units, and the gate is
  passed by small margins. Expected sealed gain over NB-087 is about +0.01.
- Lesson: a stronger single branch helps more as a replacement than as an
  extra member. The blend gains little from a fourth correlated member, but
  more from a better version of an existing one.

## Order-3 delay embedding: better on paper, not separable from order 2 (NB-104; 2026-11-14)

- Order-3 embedding [x(t); x(t + tau); x(t + 2 tau)] (123 x 123 per band) in
  place of covbal: vs NB-087 LOSO +0.0105 (6/8), known +0.0315 (4/4), gate B
  passed. It is the best development score so far.
- Against the NB-103 order-2 swap it gains +0.004 LOSO (SE 0.005, 4/8) and
  +0.009 known (3/4), below the pre-declared +0.005 LOSO selection bar. Alone it
  is about level with the order-2 branch (+0.002 LOSO, 3/8).
- Lesson: most of the lag information is already in the first lag. Higher
  orders add little on 2,655 windows, at 2.2x the features. The cost was
  modest (17 min CPU, 5 GB) because the matrix work was split by band.

## NB-103 sealed: 0.752 (NB-105 package; 2026-11-14)

- The NB-103 package (delay branch in place of covbal, plus NB-087's
  equalisation) scores 0.752 sealed, against 0.734 for NB-084. Rank 102: the
  board moved, so 0.752 now sits further from the top 10 (0.813) than 0.737 did
  at rank 55.
- The sealed gain (+0.018) lies inside the development prediction (NB-087
  +0.014 LOSO / +0.031 known over NB-084, plus NB-103 +0.007 / +0.023). The
  development gates kept predicting the sealed direction. NB-087 was never
  submitted, so the two parts cannot be separated.
- The replay script needs TRACK2_DATA_DIR. Without it benchopt's get_data_path
  fails with 'NoneType has no attribute get_setting'.
- Lesson: decision-layer and branch tweaks give about +0.01 to +0.02 each. The
  remaining gap of about 0.07 to the top 5 needs a different kind of change.

## The signed slow waveform carries little (NB-106; 2026-11-15)

- A signed 0-8 Hz waveform branch (41 x 80 at 20 Hz, causal per-session
  re-centring, LR) scores 0.459 LOSO alone, below the 0.50 precondition
  (delay 0.581, covbal 0.551). As a fusion member it gives LOSO +0.005 (6/8)
  and known -0.006 (1/4): FAILED.
- Starting the band at 1 Hz drops it to 0.389, close to chance (0.333), so
  what signal there is lies in sub-1 Hz drift within the window. That drift
  is uneven across subjects (S1 0.54, S9 0.51, S0 0.42).
- Re-centring made no difference (+0.0055 / -0.0065 without it).
- Lesson: phase-free power and lagged coupling already hold the usable
  information. Time-locked or evoked content is not a missing source. That
  leaves the representation itself (NB-107, pretrained REVE).

## Pretrained REVE does not help under the current protocol (NB-107; 2026-11-15)

- The frozen REVE probe with the covbal head recipe scores 0.548 alone with
  per-channel features (about covbal) and 0.472 with fully pooled features.
  As a 0.2 member it gives LOSO -0.006 / -0.007 and known +0.003 / -0.014.
- LP-FT fine-tuning (one seed, 202 s per unit on the 4060 Ti) memorises the
  training set (loss 1e-4). On S1 it helps (member +0.049) but on S4 it
  costs 0.010. On the known later sessions it costs 0.043 (0/4); alone it
  scores 0.34 / 0.35 on P04, about chance. Stage 1 stopped: alone 0.491
  over the screen units (< 0.55), member -0.022 (1/6).
- Our nets survive P04's session drift because of alignment and causal
  AdaBN. REVE has neither (LayerNorm, stateless), and it overfits 2,655
  windows. One good fold (S1) was not representative.
- Engineering: run_nb095 and run_nb101 set CUDA_VISIBLE_DEVICES="" when
  imported. A GPU script that imports them must set the variable first, or
  it silently runs on the CPU.

## A session-adaptive head does not rescue REVE (NB-108; 2026-11-15)

- Post-hoc rescue of NB-107, designed with Fable: causal per-session
  alignment on the input, then pooled REVE features through a BatchNorm that
  updates causally per session at test time (the AdaBN analogue), trained on
  single-session batches; 5 head epochs, 3 light fine-tune epochs (encoder
  lr 1e-5), 2 seeds.
- Stage 1 failed all three bars: alone 0.526 over S1/S4/known (< 0.58),
  member vs NB-103 -0.026 (0/6), known -0.035 (0/4). Worse as a member than
  NB-107 (-0.022), although better alone (0.491).
- The causal BN does help REVE alone (+0.029 vs plain BN; S4 0.436 vs 0.377,
  P10 s2 0.654 vs 0.597), but P04's later sessions stay at 0.40 / 0.43.
- REVE's errors are not complementary: it is wrong on 22-35% of the windows
  NB-103 gets right and right on only 4-15% of those NB-103 gets wrong.
- Lesson: on 2,655 windows the pretrained representation is weaker than our
  own branches and carries no new information. Foundation-model route closed.

## Per-session scale of the delay branch is not the gap (NB-109; 2026-11-17)

- One causal running scale per band and session (prior weight 30) on the
  order-3 delay branch's tangent features. Held-session factors were
  0.82-1.04 (S4 0.82: its features are larger than training).
- Stop rule failed: on the known units the stretched branch alone moved
  +0.0003 (1/4) against a +0.01 bar. On unseen subjects it helped a little
  (LOSO alone +0.0054, 7/8), but in the fusion only +0.0017 / +0.0013 over
  the NB-104 swap.
- The NB-104 swap reproduced: +0.0039 LOSO, +0.0090 known vs NB-103.
- The final nets were already fitted with subject-balanced weights
  (run_nb069 / run_nb074 use group_weights), so Fable's final-fit
  composition concern does not apply.
- Lesson: AdaBN's known-session gain comes from per-channel normalisation
  inside the nets, not from a global scale the covariance branch lacks.

## Subject similarity does not steer the delay head (NB-111; 2026-11-17)

- Causal refits of the order-3 delay head at windows 30/60/100/150, with
  training subjects weighted by how close the session's raw (not
  re-centred) mean log-covariance is to theirs (weights 0.5 to about 1.5).
- Stage 1 failed: known member vs the NB-104 swap +0.0013 (1/4). The branch
  alone gained a little (+0.0078, 3/4), which the fusion absorbs.
- The mechanism half-worked: P10's later sessions picked P10's own first
  session as most similar, but P04's picked subject 5 over P04's own. The
  raw covariance identifies some participants across sessions, not all, and
  the weights stayed mild (max 1.46).
- Lesson: within-session cues (scale, subject relevance, balance) add at
  most about +0.01 to the branch and almost nothing to the fusion.

## The urn replicates; cue order and early windows hold a little (NB-112, NB-113; 2026-11-17)

- NB-112: NB-100's per-run urn prior, unchanged, on the NB-104 fusion gives
  LOSO +0.0025 (5/8), known +0.0068 (3/4). Gate failed, but the sign
  replicates NB-100 on NB-087 (+0.003 / +0.011) on a different base.
- NB-113, cue order (train + val labels, 60 runs, against 2,000 within-run
  permutations, so the urn is already in the null): consecutive repeats are
  rarer than chance (0.280 vs 0.312, outside the 95% range) and run-aligned
  triplets are balanced more often (0.286 vs 0.245, just outside). The
  structure is weak: a repeat is about 10% less likely than random.
- NB-113, position: the first 30 windows of a stream score 0.035 (LOSO) and
  0.071 (known) below the rest; P10 s3 loses 0.14 there. All adaptive state
  (alignment, AdaBN, re-centring, equalisation) starts from the training
  prior with weight 30, so early windows run on the least adapted model.

## The package tolerates electrode faults (NB-114; 2026-11-17)

- Zeroing Cz or C3, adding 10x noise to either, or bursting 5% of windows
  costs the NB-110 package at most 0.004 cell-mean on four in-sample
  streams. The 0.4-weight covariance branch does not collapse on a dead
  channel (OAS shrinkage plus ridge keeps the matrix log bounded), and the
  18 nets dilute any one member.
- The channel audit flags TP7 and CP5 in several public sessions (subject 1
  very low, z -12.8), but those sessions are already inside the dev scores.
- In-sample streams make the stress optimistic; even so, a guard has nothing
  to recover.

## Temperature and cue transitions add nothing on their own (NB-115, NB-117; 2026-11-17)

- NB-115: the delay3 head is overconfident across units (nested T 1.2-1.6),
  but softening it before fusion costs -0.003 on both scopes: its sharpness
  is part of why the fixed 0.4 weight works.
- Post hoc only: with the urn on top, the tempered version gains +0.0027
  (5/8) / +0.0076 (4/4) over the plain urn. This fits NB-100's note that
  sharp probabilities override the urn prior. It was not pre-declared, so it
  is a hypothesis, not a result.
- NB-117: a first-order transition filter (P(repeat) about 0.28 in training
  runs) moves the fusion by +0.0009 / -0.0013, and by +0.0009 / +0.0026 on
  top of the urn. The cue-order structure NB-113 found is real but too weak
  to change decisions.

- NB-116b packages the post-hoc combination (single T 1.486 fitted on all
  LOSO folds): vs NB-116 +0.0036 LOSO but only 3/8 folds up (S2 and S9
  carry it), +0.0076 known (4/4). Treat the LOSO part as noise and the
  known part as a hypothesis.

## The decision layer is exhausted (NB-118, NB-119; 2026-11-17)

- NB-118: closed-loop equalisation at gamma 1.5, the best known-session
  variant on NB-084 (+0.043), gives only +0.0039 / +0.0013 on the NB-104
  fusion and loses on top of NB-116b. Its earlier gain was absorbed by the
  stronger base.
- NB-119: giving delay3 0.5 of the fusion costs -0.014 on known (0/4). As
  with covbal (NB-097a), a stronger covariance branch does not earn more
  weight: the nets carry the known sessions.
- With NB-112 to NB-119, every decision-layer change (balancing, urn,
  transitions, temperature, weights, equalisation strength) has now been
  tried on the current stack. Remaining gains would need new information,
  not a new decision rule.

## The delay-order trend stops at 3 (NB-120; 2026-11-17)

- An order-4 embedding (164 x 164 per band) is slightly better alone than
  order 3 (+0.0034 LOSO, +0.0016 known) but adds nothing in the fusion
  (-0.0006 / -0.0001) and costs -0.0055 on both scopes on the NB-116b stack.
- Order 3 stays. With NB-112 to NB-120 closed, the delay branch and the
  decision layer are both exhausted on this data.

## Delay-embedded input does not transfer to the nets (NB-121; 2026-11-17)

- A single aligned ShallowNet on [x(t); x(t + 3)] (2 seeds, 20 s per net on
  the GPU) is nearly as good alone as the 6-family net average on LOSO
  (-0.009), but much weaker on P04's later sessions (s2 0.455 vs 0.549).
- As a 7th family it adds +0.0049 LOSO (5/8) and costs -0.0091 known (0/4);
  on the NB-116b stack -0.0170 known. Gate failed.
- The lag structure that helps the covariance branch does not help the nets
  across sessions: per-channel phase offsets seem to be session-specific.

## Fable review of the LOSO-vs-known trade-off (2026-11-18; read-only)

- One window flip moves a unit by about 0.005; NB-121's known -0.009 is two
  units changed and two unchanged (about 7 windows).
- P04 s2/s3 behave like a hard unseen subject (nets confidence 0.56,
  entropy 0.92, family agreement 0.60, as S4). The nets lose class 1 there;
  ms collapses to class 0; delay3 is the best branch on P04. The nets carry
  P10, not P04, so "costs on known" land on different units per change.
- No label-free per-session signal (11 tested, 22 post hoc correlations,
  best r -0.53) separates known from unseen sessions; dispatch stays closed.
- Six unplanned fusion variants (per-branch equalisation, dropping ms,
  geometric fusion, ...) were all within +-0.004 LOSO / +0.009 known.

## Subject dispatch is closed (NB-122; 2026-11-18)

- A subject-ID ShallowNet with causal AdaBN, cumulative posterior over the
  first 60 windows, identifies P04's later sessions in 0 of 16 fold-streams
  (mostly as subject 2) and P10's in 8 of 16. Unseen subjects also get
  posteriors of 1.00, so no threshold separates known from unseen.
- With NB-079 (covariance fingerprints) this closes known-participant
  dispatch: subject identity learned from one session does not carry to the
  next.

- NB-123 (2026-11-18): putting NB-121's shD in ms's 0.1 slot fails (-0.0011 /
  -0.0053 vs NB-110; -0.021 known on NB-116b). ms is weak alone and collapses
  on P04, yet it helps the fusion more than a far stronger net that shares
  the nets' errors: diversity, not strength, earns the small slot (NB-054).

- NB-125 (2026-11-19): a signed-waveform net (no squaring or log) sharing the
  ms slot gives LOSO +0.0028 (6/8) and known -0.0001; on NB-116b +0.0024 /
  -0.0039. It is weak alone (P04 s2 0.31) and its different errors are worth
  only a few windows per unit.

## The urn confirms; the temperature does not (NB-124; 2026-11-19)

- Re-fitting the delay3 head at C 3e-4 (the standard confirmation step):
  the per-run urn on top gains +0.0048 LOSO (5/8) and +0.0135 known (4/4),
  stronger than at C 1e-3. NB-116's step is real.
- NB-116b's temperature step reverses: -0.0005 LOSO (2/8), -0.0068 known
  (0/4). At C 3e-4 the head is already softer (T 1.19 instead of 1.49), and
  the extra softening only helped the sharper C 1e-3 head. The post-hoc gain
  was fragile, as flagged when it was built.
- Submission consequence: NB-116 replaces NB-116b as the lead candidate.

## Within-window time course: strong alone, redundant in the fusion (NB-126/127; 2026-11-19)

- delay3 computed separately on each half of the 4 s window (two heads, product) beats
  full-window delay3 alone by +0.059 LOSO (8/8 up) and +0.014 known. Pooling the whole
  window throws away real information for the covariance branch.
- In the fusion it adds nothing: averaged with d3, +0.0049 / -0.0025 vs NB-116; swapped in,
  +0.0073 (5/8) / -0.0126 (1/4). The nets already pool in 0.5 s steps, so the time course is
  there; the stronger covariance branch only moves the usual LOSO-for-known trade-off.
- Use the project .venv interpreter; the system Python 3.11 cannot parse the builder.
- NB-128: quarters (1 s segments) are weaker than halves alone (-0.016 LOSO, -0.014 known) and fail
  in the fusion (-0.0019 / -0.0075 vs NB-116). 96-118 samples are too few for a 123 x 123 covariance;
  the time-course direction is closed.

## Per-session re-fusion has no headroom, even with labels (NB-129; 2026-11-19)

- Fitting a per-class bias, per-member weights or a full LR on the TRUE labels of each session's first
  half and scoring the second half loses to NB-116 everywhere (known -0.05 to -0.06, 0/4; LOSO -0.01 to
  -0.02). Class balance and member reliability drift within a session, so half-session calibration does
  not transfer; the causal equaliser plus the urn already do better. Fable's option B is closed.
- The FAQ says the sealed known cells are later sessions of ALL ten public participants (plus ten new
  ones), not only P04/P10. Up-weighting P04/P10 in training (Fable option A) can only reach a small share
  of sealed cells.

## NB-116 sealed: 0.753 (2026-11-19)

- NB-116 scored 0.753 sealed (644 s), +0.001 over NB-105 (0.752). The dev estimate was 0.758-0.764.
  Dev gains of this size (+0.006 LOSO, +0.016 on 4 known units) are mostly noise on the sealed set;
  only changes far outside dev noise (NB-084 -> NB-105 type steps) are worth a submission.

## SPD net member and the public field (NB-130, research; 2026-11-19)

- A TSMNet-style SPD net trained from scratch is weak alone (LOSO 0.543, P04 0.448) and adds +0.003 / +0.003
  in the ms slot (fail). Fable's review options A-C are all closed or deprioritised.
- Leaderboard 17 Nov: 263 entries, top 10 at 0.834-0.859 (a tight cluster: probably a shared recipe),
  organisers' best sealed baseline SincShallowNet 0.588. Final ranking uses the best sealed score.
  Public entrant repos (Agnuxo1 0.458 sealed, AGRamirezz REVE-LoRA, dpny518 LOSO 57.7%) offer nothing new.
- Inference: with our LOSO already about 0.69, the leaders' gap most likely sits in the known-participant
  cells (later sessions of all ten public participants), where our stack's subject-invariance may cap scores.

## Invariance is not what caps the known participants (NB-131; 2026-11-19)

- Removing alignment or AdaBN from the nets, or the per-session re-centering from delay3, lowers the known
  units (P04/P10 later sessions) as well as LOSO: unaligned nets -0.036, no AdaBN -0.008, no re-centering
  -0.016 in the fusion (-0.127 for delay3 alone). The session shift dominates even for seen participants.
- Training-weight schemes cannot be judged on dev: in the known split each training participant has one
  session, so subject-, session- and window-balanced weights coincide.
- So the leaders' gap is not explained by our invariance design; its source remains unknown.

## Linear subject erasure adds nothing after re-centering (NB-132; 2026-11-19)

- LEACE (Identity Trap paper, arXiv 2606.06647) on delay3's tangent features changes nothing (+0.0000 LOSO,
  -0.0027 known). It removes only subject differences in the feature MEANS, and per-session re-centering
  already zeroes each session's mean, so just 6-8 of 53,382 directions were erased. Whatever subject
  information remains is not linear in the mean; first-moment erasure is redundant with our pipeline.

## The interface leaves no usable trace in the EEG (NB-133; 2026-11-19)

- Even with the TRUE interface, re-centering per (session, interface) instead of per session loses (-0.005 LOSO,
  -0.010 known on the light OAS model); grouping the prior equalisation by interface does nothing (+0.0006).
- For unseen subjects the interface cannot be read from the EEG: window AUC 0.58, run-level accuracy 0.54,
  label-free grouping of later runs with run 1 / run 2 at 0.56. Per-interface adaptation is closed.

## Label shift does not bias our re-centering (NB-134; 2026-11-19)

- Rebuilding the causal reference as a class-balanced mean with TRUE labels gains only +0.004 LOSO / +0.005
  known (light OAS model). Runs are class-balanced and the N0 30 prior smooths the start, so label-free
  corrections of the reference (OSPDIM, arXiv 2608.05315) have no room.

## Cue order is random; literature offers no lever beyond our stack (NB-135; 2026-11-19)

- Label sequences agree across runs at 0.355 (chance 0.333); repeats of the previous class 0.29. No shared
  schedule to exploit beyond per-run class balance (the urn).
- Public Track 2 repos report about 0.58 LOSO. Large pipeline benchmarks (Barbaste, Vasques et al.) rank tangent
  space and CSP first; the MEG study of these three tasks finds word-vs-subtraction the hardest pair.
- The official FAQ allows training on the eyes-open/eyes-closed rest runs (never sent to predict).

## Subtraction vs word generation is the weak pair, but re-weighting it fails (NB-137; 2026-11-19)

- NB-116 on unseen subjects: recall MI 0.76, SUB 0.68, WORD 0.65; pairwise SUB-WORD 0.764 vs 0.81-0.83 for the MI
  pairs. delay3 alone is poor on SUB-WORD (0.62) where the nets reach 0.74 (known: 0.77 vs 0.80).
- Splitting the SUB/WORD mass by the nets' ratio loses (-0.010 LOSO, -0.045 known): d3 is complementary on the
  pair even though weaker alone. A gain on this pair needs new information, not re-weighting.

## Rest recordings do not help the nets (NB-136; 2026-11-19)

- Adding the 616 eyes-open baseline windows as a fourth class (weighted as one task class per subject,
  rest logit dropped at test): fusion -0.001 LOSO / -0.003 known, nets alone +0.001 / -0.009. The fourth
  training-data change to fail after external data, crops and extra windows (NB-089/090/091).

## A dedicated SUB-vs-WORD head does not separate the pair better (NB-138; 2026-11-19)

- A binary delay3 LR trained on SUB and WORD windows only is no better on that pair than the 3-class head
  (-0.005 LOSO, +0.002 known pairwise); in the fusion +0.004 LOSO but -0.007 known (0/4). The 3-class head is
  not trading the boundary off; delay3 simply lacks the SUB/WORD information.

## Spectral-shape and complexity features do not separate SUB from WORD (NB-139; 2026-11-20)

- 1-Hz log-PSD (1-45 Hz), Hjorth mobility/complexity, spectral and permutation entropy and the aperiodic slope,
  causally re-centred per session: alone 0.464 LOSO (d3 0.583); SUB/WORD expert 0.549 vs d3 0.619 / nets 0.743.
  As a 0.1 member +0.0004 / -0.0053; as a pair product of experts -0.029 / -0.025. The pair information our
  models can reach is already in the covariance branches and the nets.

## Finer filter bank adds nothing (NB-140; 2026-11-20)

- 13 narrow bands (1-3 ... 45-70 Hz) through the covariance pipeline: alone 0.535 LOSO vs 0.551 for the 7-band
  control and 0.583 for d3; as a 0.1 member -0.0026 / -0.0077. Narrow bands split the same spatial information
  more noisily.

## The sealed stream is no longer chronological (NB-141; 2026-11-20)

- Official Track 02 page: "Sealed order updated. Windows no longer follow acquisition chronology." The FAQ no
  longer says runs are ordered; sessions remain separate streams with resets. All dev replays were chronological.
- Re-scoring the decision layer on within-session shuffles (3 seeds, saved member probabilities): the urn loses
  (NB-116 vs NB-110 -0.0034 LOSO 2/8, +0.0004 known) and NB-116's known score falls 0.765 -> 0.747. No
  equalisation setting beats NB-110 by +0.015. Explains NB-116 sealed +0.001 over NB-105. Dev should be shuffled.

## Label-free class-mean tracking collapses (NB-142; 2026-11-20)

- delay3 features (re-centred in shuffled order) -> PCA 20 -> shared-covariance LDA. Re-estimating class means from
  the TRUE labels of the first half lifts the second half by +0.130 LOSO (7/8) / +0.040 known: class means do move
  per session. But soft equal-prior EM, causal or full, loses about 0.08 to the source means: unlabeled clusters in
  the subspace are not the classes. In the fusion -0.020 / -0.024 vs shuffled NB-110. The per-session class
  geometry is only reachable with labels.

## Faster re-centering helps delay3 alone, not the fusion (NB-143; 2026-11-20)

- On shuffled streams a smaller re-centering prior lifts delay3 alone (n0 10: +0.013 LOSO 8/8, +0.023 known;
  n0 5: +0.016 / +0.036), most in the first 30 windows. In the fusion it is +0.001 / +0.005 (best combination
  +0.007 / +0.004): the nets and the equalisation already cover the early windows.

## Faster cold start for the nets and an order filter add nothing (NB-144, NB-145; 2026-11-20)

- Nets re-run on shuffled streams with joint alignment / AdaBN prior n0 10 or 5 (with delay3 n0 10 / 5): fusion
  -0.001 / +0.013 and +0.001 / +0.012 vs the shuffle-consistent n0 30 stack; the nets alone do not improve. A
  known-only gain of this size did not transfer before (NB-116).
- A label-free order filter gated on excess agreement of consecutive predictions is a safe no-op on real orders
  but recovers almost nothing on synthetic class-blocked orders (+0.004); a more sensitive gate misfires on random
  shuffles (excess agreement reaches 0.25 by chance) and loses up to 0.018. The order route is closed.

## Longer training and a modern schedule do not help the nets (NB-146; 2026-11-20)

- sh / sha retrained with constant lr to 150 epochs (snapshots 20, 45, 90, 150) and with cosine lr + label
  smoothing 0.1 for 150 epochs. In the fusion: 20 epochs loses (-0.006 / -0.008); 45, 90 and 150 epochs and the
  cosine recipe all sit within +-0.007 of NB-110, the size of the change from simply retraining at 45 epochs with
  new seeds. The nets are on a plateau; training length and schedule are not the bottleneck.

## Teacher-steered class-mean tracking does not help the fusion (NB-147; 2026-11-21)

- Using the fused NB-110 posterior instead of the LDA's own responsibilities stops NB-142's collapse on unseen
  subjects (tracked LDA alone +0.022 over source means) but not on known sessions (-0.031). The 20-dim LDA (0.47)
  is far weaker than d3 (0.57); blended into the delay slot it loses -0.017 / -0.013. Closed.

## The sealed order change was worth +0.003 (NB-148; 2026-11-21)

- NB-148 (NB-110 with delay3 / AdaBN / alignment priors 10, chosen on shuffled-stream dev) scored 0.756 sealed vs
  0.753 for NB-110 and NB-116: exactly the +0.003 expected. The first lever chosen on a dev protocol that matches
  the sealed stream (shuffled) transferred as predicted; chronological-dev gains of +0.005-0.015 had not.

## Within-session neighbourhood structure is too weak to refine the fusion (NB-149, NB-150; 2026-11-21)

- In delay3 PCA-64 cosine space, a window's 10 nearest same-session neighbours share its class only 0.49 of the
  time on unseen subjects and 0.41 on known later sessions (chance 0.33). Smoothing the fused NB-110 posterior over
  causal neighbours (a 0.3) loses -0.009 / -0.026; even the non-causal full-session bound loses (-0.003 / -0.028).
- Balanced 3-way clustering of each session fares worse: clusters match classes at 0.45 / 0.42, far below the
  teacher (0.69 / 0.74), and the fused result drops -0.097 / -0.138. Session geometry in these features is not
  class-aligned enough for label-free propagation or clustering. Closed.

## A better REVE fine-tune is still not a useful fusion member (NB-154; 2026-11-21)

- Five recipes with a small per-channel head, augmentation and inner-validation early stopping. Plain LoRA,
  top-4 unfreezing and layer-wise lr decay sit at 0.45-0.54 alone; LoRA plus NB-108's causal alignment and causal
  session BN reaches 0.617 (best REVE result; nets alone 0.665). Session adaptation, not the fine-tuning method,
  is what helps (+0.075). Every recipe is negative as a 0.2 fusion member (-0.004 to -0.009; known -0.008 to
  -0.021), with P04 later sessions the weak spot. The recipe was not the only problem; REVE stays closed.

## NB-156 sealed (2026-11-21): REVE member transferred in full

- NB-148 + REVE R4 member (0.2) scored 0.775 sealed (944 s), +0.019 over NB-148 0.756. Dev predicted +0.016 on
  LOSO and -0.005 on known units; the sealed gain matched or beat the LOSO gain instead of shrinking to the usual
  1/6. Decision-layer and delay-branch gains (NB-105 to NB-148) were small on sealed because they mostly tuned the
  same information; REVE adds a genuinely different representation (pretrained on external EEG), which is the kind
  of gain that transfers. The 10 new sealed participants likely benefit most, as on dev LOSO.
- Lesson: the earlier "REVE closed" calls (NB-107, NB-108, NB-154 stage 1) were about the recipe, not the model.
  Causal per-session alignment + causal session BN + LoRA was the combination that worked. A member that fails a
  stand-alone bar can still be the biggest fusion gain; dev-to-sealed transfer depends on how new the information
  is, not only on the dev delta.

## Track 2 closing summary (2026-11-21)

Final sealed score 0.775 (NB-156). The full retrospective, covering the sealed history, the final model, what worked,
what was closed and what we would do differently, is in `docs/15-track2-final-retrospective.md`. The two lessons
that matter most: new-information levers transfer to sealed while tuning transfers at about 1/6, and a direction
should not be closed because one or two recipes failed.
