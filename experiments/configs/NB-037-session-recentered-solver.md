# NB-037 — NB-036 primary as a streamed Track 2 solver

Status: **designed, not run.**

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
.venv\Scripts\python.exe -m pytest tracks\bci_decoding\test_recentered_oas.py -q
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

Pending.
