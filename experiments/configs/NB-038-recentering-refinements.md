# NB-038 — bounded refinements of the re-centering model (LOSO only)

Status: **completed** (run manually 2026-11-01). Primary did not meet the adoption bar; NB-037 unchanged.

## Question

Can the NB-036/037 model (`n0 = 30`, all 7 bands, LR C=1e-3) be improved by
three small, prior-motivated changes: a smaller training prior (`n0`), dropping
the 45--70 Hz band, and a different head regularization?

## Why these and only these

- NB-036: `ai_causal_n10` (`0.5512`) was nominally above `ai_causal_n30`
  (`0.5408`), a difference inside the noise. `n0` sets how fast the session
  reference takes over from the training prior.
- NB-034/035: dropping 45--70 Hz was neutral (`+0.001` log-Euclidean,
  `-0.005` tangent), and that band is the most exposed to EMG and line noise.
  Fewer features is the safer direction on a sealed set.
- NB-034: head regularization barely mattered on static features; re-centering
  could change that, so C is checked once at two neighbours.

## Protocol

Identical to NB-036: cached OAS covariances with run order
(`tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz`), LOSO over subjects
(0,1,2,4,5,6,7,9), affine-invariant causal re-centering, official cell-mean
balanced accuracy, paired folds.

**The public test split is not scored.** NB-036 and NB-037 have already read it;
nothing further is selected on it. A change that passes here still needs an
official-stream check (as NB-037 did) before packaging.

## Variants (7)

| Variant | n0 | Bands | C | Role |
|---|---:|---|---:|---|
| `base` | 30 | all 7 | 1e-3 | reproduces NB-036 `ai_causal_n30` (`0.5408`) |
| `n10` | 10 | all 7 | 1e-3 | diagnostic |
| `n5` | 5 | all 7 | 1e-3 | diagnostic |
| `b6_n30` | 30 | no 45--70 Hz | 1e-3 | diagnostic |
| **`b6_n10`** | 10 | no 45--70 Hz | 1e-3 | **pre-declared primary** (two independently motivated changes, C left alone) |
| `c3e-4` | 30 | all 7 | 3e-4 | diagnostic |
| `c3e-3` | 30 | all 7 | 3e-3 | diagnostic |

Extra diagnostic: plain accuracy of the first 20 windows of each session vs. the
rest (pooled LOSO predictions), to show how fast adaptation pays off.

## Decision rules (pre-declared)

Adopt the primary over the current NB-037 model only if, against `base` on the
same folds:

1. paired mean LOSO improvement >= `+0.02`;
2. at least 6 of 8 folds improve;
3. `base` reproduces `0.5408` (otherwise the run is invalid).

Otherwise keep NB-037 unchanged and stop sweeping these knobs: the remaining
differences are inside the fold noise. A diagnostic variant that wins but is not
the primary is a lead only, never an adoption. If the primary is adopted it
becomes NB-039 (retrain, stream-check, repackage).

## Cost and safety

Seven variants x 8 folds, one logistic regression per fold, no test scoring.
Order of magnitude 15--25 minutes (not measured). Resumable; the CSV is replaced
atomically per variant, so a freeze loses at most the variant in progress.

## Commands (run manually)

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
.venv\Scripts\python.exe scripts\run_nb038_recentering_refinements_cv.py
.venv\Scripts\python.exe scripts\run_nb038_recentering_refinements_cv.py --summary-only
```

Outputs: `tracks/bci_decoding/outputs/NB-038/results_nb038.csv`.

## Result

Run manually 2026-11-01 (7 variants, LOSO only; the public test split was not
scored). `base` reproduced NB-036's `0.5408`, so the run is valid. Per-fold scores:
`tracks/bci_decoding/outputs/NB-038/results_nb038.csv`.

| Variant | n0 | Bands | C | LOSO | Fold SD | Paired d vs `base` | SE | Folds improved | Acc first 20 | Acc after 20 |
|---|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| `base` | 30 | 7 | 1e-3 | 0.5408 | 0.122 | – | – | – | 0.4550 | 0.5182 |
| `n10` | 10 | 7 | 1e-3 | 0.5512 | 0.119 | +0.0104 | 0.007 | 6/8 | 0.4400 | 0.5288 |
| `n5` | 5 | 7 | 1e-3 | 0.5519 | 0.121 | +0.0111 | 0.007 | 5/8 | 0.4450 | 0.5288 |
| `b6_n30` | 30 | 6 | 1e-3 | 0.5359 | 0.116 | -0.0049 | 0.006 | 3/8 | 0.4400 | 0.5147 |
| **`b6_n10` (primary)** | 10 | 6 | 1e-3 | **0.5459** | 0.127 | **+0.0051** | 0.008 | 5/8 | 0.4500 | 0.5218 |
| `c3e-4` | 30 | 7 | 3e-4 | 0.5464 | 0.125 | +0.0056 | 0.004 | 5/8 | 0.4450 | 0.5218 |
| `c3e-3` | 30 | 7 | 3e-3 | 0.5427 | 0.119 | +0.0019 | 0.005 | 3/8 | 0.4650 | 0.5212 |

### Decision rules, applied

1. Primary paired gain >= `+0.02`: `+0.0051` (SE 0.008). **Fail.**
2. >= 6 of 8 folds improve: 5/8. **Fail.**
3. `base` reproduces `0.5408`: yes. **Valid.**

**Decision: keep NB-037 unchanged and stop sweeping these knobs.** No variant,
primary or diagnostic, reaches the bar, and every difference is within about one
to one-and-a-half SE.

### Findings

- A smaller training prior is the only direction that looks consistently
  positive (`n10` `+0.010`, 6/8; `n5` `+0.011`, 5/8), but it is ~1.5 SE and
  below the `+0.02` bar. It is a lead for a later, independent confirmation, not
  an adoption.
- Dropping 45--70 Hz is neutral to slightly negative (`-0.005` at `n0 = 30` and
  `-0.005` at `n0 = 10`). With NB-034/035 this closes the band-removal question:
  there is no accuracy reason to remove it, and no robustness evidence either
  way.
- Head regularization under re-centering is as flat as it was on static features
  (`+0.002` to `+0.006`).
- Warm-up cost: plain accuracy over the first 20 windows of a session is about
  `0.44--0.47` versus `0.51--0.53` afterwards (chance `0.33`), roughly 7 points
  lower. The first-20 figures rest on about 200 windows and differ across
  variants by less than their noise, so no variant is shown to warm up faster.
  Most of the remaining gap to the whole-session oracle (`0.5640` vs. `0.5408`)
  could be this early period, which suggests a better *prior* for early windows
  rather than a different `n0`.

## Decision

NB-037 stands as the leading candidate. Re-centering knobs (`n0`, bands, C) are
exhausted at the fold-noise level. Remaining levers are structural: more training
subjects (NB-039), a label-free logit or prior correction, a stretch step after
re-centering, and online pseudo-label adaptation.
