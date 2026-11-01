# NB-037 — NB-036 primary as a streamed Track 2 solver

Status: **completed** (run manually 2026-11-01). All acceptance criteria passed.

## Question

Does the NB-036 result (LOSO `0.5408` vs. `0.4868`; public test `0.5058`)
survive implementation as a real `Solver`, trained on the public train split and
evaluated through the official one-window-at-a-time Benchopt stream, and does it
beat the packaged NB-032 OAS model (`0.4525`)?

## Design

Solver: `tracks/bci_decoding/solvers/session_recentered_oas_logcov.py`
(`SessionRecenteredOASLogCov`). Config: `training_nb037_session_recentered.yml`.

- **Representation:** exactly NB-036 `ai_causal_n30`: 7 bands, per-window OAS
  covariance (float32 as in the cache, then float64), running log-Euclidean
  session reference blended with the training mean through `N0 = 30`
  pseudo-windows, whitening by `exp(-m_t/2)`, log, upper triangle.
- **State:** `_log_sum` (bands x 41 x 41, float64) and `_count`, plain
  attributes, so `weights.pt` holds only `m_train`, standardizer, head and
  fixed masks/indices. `reset_state()` clears them; the harness calls it on a
  fresh `copy.deepcopy` per session. A batch is processed window by window, so
  it is causal even if `B > 1`.
- **Training (deterministic, no seed):** one pass over the train loader stores
  band covariances; sessions are replayed in acquisition order (BIDS run, then
  onset) through the *same* `_step` used at inference, each from a reset state;
  then standardizer (`mean`, `std + 1e-6`) and
  `LogisticRegression(C=1e-3, max_iter=500)`, copied into `nn.Linear`. Run
  numbers are read from the loader's segment triggers (local training only; the
  submission needs none of that at inference).
- **Self-contained:** one file plus `weights.pt`; imports only torch, numpy and
  the worker's `benchmark_utils.base_solver`. scikit-learn is imported only
  inside `fit`.

## Differences from the NB-036 CV to watch

| NB-036 (CV) | NB-037 (solver) | Expected effect |
|---|---|---|
| LOSO fits on 7 subjects; its public-test number fits on 8 (train+val) | the Benchopt train loader holds only the 6 train-split subjects | somewhat less training data; same set the NB-032 comparison used |
| vectorised cumsum | incremental `_step` | identical (covered by the unit test) |
| cached float32 covariances | recomputed per window | identical up to float noise |

The official number is comparable to NB-032's `0.4525` like for like (same
training subjects) and only loosely to NB-036's public-test `0.5058` (fit on 8
subjects), not to its LOSO. Fitting on train+val for a final package would need
the val windows passed to `fit`; that is out of scope here.

## Compliance (`docs/04-track2-compliance-checklist.md`)

- `predict(X)` uses only the EEG window; no metadata, labels or paths.
- Adaptation uses the current and earlier windows of the same session; no
  future window, no whole-recording statistic.
- Mutable state is only on the model copy and is cleared by `reset_state()`;
  covered by `test_recentered_oas.py` (written, not yet run) (reset, deepcopy isolation, causality,
  state absent from `weights.pt`).
- No downloads or writes at inference; one `submission.py` and `weights.pt`.
- Public data only (PROTEUS train split); no external weights.
- Inference cost: three batched 41x41 `eigh` per band per window; the
  stream is a few thousand windows. Expected far below the 60-minute limit but
  **measure** during the local replay.

## Procedure (run manually)

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
$env:NEURALBENCH_EXTRACT_CPUS = "1"
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
.venv\Scripts\python.exe tracks\bci_decoding\test_recentered_oas.py
benchopt run tracks/bci_decoding --config experiments/configs/training_nb037_session_recentered.yml
```

`Remove-Item Env:COMPET_SUBMISSION_DIR` matters: if the variable is left over from
a package replay, the training run writes its `submission.py`/`weights.pt` into
that staging folder (see "Staging-folder warning").

## Acceptance criteria (pre-declared)

1. The unit tests pass.
2. Official `balanced_accuracy_cell_mean` exceeds NB-032's `0.4525` **and** lies
   within `0.05` of NB-036's public-test `0.5058`. A much lower value means the
   streamed path differs from the CV path (a bug to find, not to tune away).
3. Inference over the public test stream completes in minutes (record time).

If criteria hold, package it as a new folder (`submissions/NB-037-session-
recentered/`), replay it with the local command in `docs/07`, hash the ZIP, and
only then decide whether to spend a warm-up submission. If criterion 2 fails,
debug the stream path before any refinement (NB-038).

## Staging-folder warning

`submissions/NB-032-oas-logcov/` no longer contains the NB-032 package: its
`submission.py` is the NB-033 temporal solver (it imports a sibling module
and is not self-contained) and `weights.pt` has a different hash
(`457D3DBB...`, not the documented `08EC3184...`), probably because the NB-033
training run executed with `COMPET_SUBMISSION_DIR` still pointing there. The
**uploaded ZIP is intact** (`DD90CF2D...`; its `submission.py` is the NB-032 one
and does not import sibling files). Do not re-zip from that folder; rebuild it
from `tracks/bci_decoding/outputs/FilterBankOASLogCovSeed48/` if it is needed
again.

## Result

NB-037 completed through the official Benchopt stream (one window per
`predict`, a deep-copied model reset per session), seed 37, 2026-11-01. Run
artifacts: `tracks/bci_decoding/outputs/benchopt_run_2026-11-01_14h52m42.parquet`
and `.../SessionRecenteredOASLogCov/` (`submission.py`, `weights.pt`, SHA-256
`7153195B63A97853B3914FCE54E2D05F911EC67298EAD48533B8A51A8251572B`).

| Metric | Value |
|---|---:|
| `balanced_accuracy_cell_mean` (8 cells) | **0.515352** |
| session mean | 0.514627 |
| pooled balanced accuracy | 0.514442 |
| accuracy | 0.513907 |
| Benchopt `time` | 14.63 s |

| Reference | Cell-mean | NB-037 difference |
|---|---:|---:|
| NB-032 OAS seed 48 (packaged, best seed) | 0.452454 | +0.0629 |
| OAS three-seed mean (NB-030--032) | 0.438977 | +0.0764 |
| NB-025 stateless window-norm EEGNet | 0.350900 | +0.1645 |
| NB-036 public-test value (fit on 8 subjects) | 0.5058 | +0.0096 |

### Acceptance criteria

1. Unit tests: all five passed (run by the user before the experiment).
   **Pass.**
2. Official cell-mean above NB-032's `0.4525` **and** within `0.05` of NB-036's
   public-test `0.5058`: `0.5154` is `+0.063` above NB-032 and `+0.010` above
   NB-036's value. **Pass.** The streamed one-window path reproduces the CV path;
   there is no sign of a path mismatch.
3. Completes in minutes: the whole run (extraction, fit and the stream) finished
   in under about one minute of wall time. **Pass.** The per-window inference
   time was not recorded separately.

### Findings

- The NB-036 gain carries through to the real stream: `0.5154` against the
  `0.4525` of the best static OAS model, with the deterministic head and
  only the 6 train-split subjects (NB-036's public-test number used 8).
- It lands slightly above NB-036's `0.5058`, within the noise expected from 4
  test sessions (2 subjects). Do not read the `+0.010` as a real improvement.
- The model is seed-free: re-running gives the same weights, so there is no
  seed spread to report (unlike NB-030--032's `0.012` SD).
- `weights.pt` is 367 KB.

### Caveats

- The public test split has 2 subjects and 8 cells and carries the usual
  selection risk: it was the single untouched check for NB-036, and NB-037 reads
  it again. NB-036 and NB-037 were not tuned on it, but any further variant
  must be judged by LOSO, not by this number.
- This is cross-subject, class-balanced public data. The sealed set mixes later
  sessions of known participants with new participants; the gain there is
  unmeasured. Re-centering assumes roughly balanced classes within a session.
- The platform warm-up score has not been obtained.

## Decision

**Package NB-037 as the new leading submission candidate** (replacing NB-032,
`0.4525`). Packaging steps, in a *fresh* folder (see the staging-folder warning
above): copy `submission.py` and `weights.pt` from
`tracks/bci_decoding/outputs/SessionRecenteredOASLogCov/`, leave out any
`training_state.pt`, replay it locally with `COMPET_SUBMISSION_DIR` pointing at
that folder and `-s <folder>\submission.py` (the `docs/07` command), then ZIP the
two root files and record the ZIP hash. Spend a warm-up submission only after the
local replay reproduces `0.5154`. Then proceed to NB-038 (bounded refinements on
LOSO only).

## Packaging and local replay (2026-11-01)

A fresh folder `submissions/NB-037-session-recentered/` holds an inference-only
`submission.py` and the unchanged `weights.pt` (SHA-256 `7153195B...251572B`).
Inference-only replay (`-d "BCI[study=dreyer2026proteus]"`, default
`training=False`) gave `balanced_accuracy_cell_mean = 0.515352`, identical to
the training run. ZIP: `submissions/NB-037-session-recentered.zip`, SHA-256
`B289B34265231BC230B1FE600245A036B1064F12F767C79EE43F4D2B96A43475`, root entries
`submission.py` and `weights.pt`. Details: `docs/08-nb037-session-recentered-submission-package.md`.
