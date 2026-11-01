# NB-039 — more training subjects for the re-centering model

Status: **completed** (NB-039a, NB-039b; NB-039c not run). NB-037 stays the candidate of record.

## Question

The deployed NB-037 model is fit on the 6 train-split subjects only, because the
Benchopt `fit` never sees the validation windows. With so few subjects, does
training on more of the public subjects improve cross-subject accuracy, and does
an 8-subject model hold up on the official stream?

## Steps

### NB-039a — subject-count learning curve (LOSO)

`scripts/run_nb039_subject_count_cv.py`. For each held-out development subject,
fit the NB-036/037 pipeline (affine-invariant causal re-centering, `n0 = 30`,
all 7 bands, LR C=1e-3) on k of the other 7 subjects and score the held-out
one. k = 2, 4, 6, 7 with 4, 4, 4, 1 random subsets per (held-out, k) (fixed
RNG), subsets averaged within a fold before folds are compared. k = 7 is plain
LOSO (`0.5408`); k = 6 matches the 6 subjects NB-037 used. Public test is not
used.

Pre-declared reading:

- *More subjects help* if the fold-mean curve is non-decreasing from k = 2 to 7
  and the paired 6 -> 7 step is not negative beyond `-0.01`. The size of the
  6 -> 7 step is the expected size of the 6 -> 8 gain (roughly twice it).
- If the curve is flat or the step is negative, subject count is not the
  bottleneck: stop; skip NB-039b/c.

### NB-039b — offline fit and parity

`scripts/run_nb039_offline_fit.py` repeats the solver's `fit` (same `_step`
path, acquisition-order replay, standardizer, LR C=1e-3) on the cached
covariances and writes `weights.pt` in NB-037's exact format, so the unchanged
inference-only `submission.py` loads it.

1. **Parity gate:** `--subjects train --parity-with <NB-037 weights.pt>` must
   print `PARITY OK` (masks, `m_train`, standardizer match to float noise; the
   head matches to about `1e-3` relative because the row order differs). If it
   does not, the offline path is not trusted and nothing below proceeds.
2. **8-subject fit:** `--subjects dev` (train + val). The four public test
   sessions stay held out.
3. **Package and stream-check** the 8-subject weights in a fresh folder with the
   NB-037 `submission.py`, replay inference-only, and compare with NB-037's
   `0.515352` on the *same* four test sessions (a like-for-like A/B: only the
   training subjects change).

Acceptance (pre-declared): 8-subject official cell-mean >= `0.505` (NB-037 minus
`0.01`, allowing for 4-session noise) **and** NB-039a reads "more subjects
help". The A/B is a non-regression check, not proof of a gain: four sessions
cannot resolve a difference of a few hundredths.

### NB-039c — final fit on all public subjects (optional, user decision)

`--subjects all` fits on all 10 public subjects. No public held-out data remains,
so the model cannot be scored locally; its justification is the NB-039a curve
and the verified code path (parity on 6, A/B on 8). Do this only if NB-039a and
NB-039b pass, and treat the result as unverified until the warm-up score.

## Risks

- The learning curve is noisy (8 folds, fold SD about `0.12`); with four draws
  per cell it is a direction, not a precise slope.
- More subjects may help the average but add heterogeneity; the curve will show
  this as a plateau.
- The sealed split mixes known and new participants; subject count helps
  generalisation to new participants most, and later sessions of known
  participants less. Unmeasured.
- Offline `fit` duplicates the solver's fit logic by design (the solver file is
  frozen at its NB-037 state); the parity gate is what protects against drift.

## Cost

NB-039a: 8 folds x 13 fits = 104 fits plus featurisation, roughly 25--35 minutes
(not measured). NB-039b: seconds to a couple of minutes per fit. All scripts are
resumable or one-shot and write atomically.

## Commands (run manually)

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue

# NB-039a: learning curve
.venv\Scripts\python.exe scripts\run_nb039_subject_count_cv.py
.venv\Scripts\python.exe scripts\run_nb039_subject_count_cv.py --summary-only

# NB-039b: parity gate, then the 8-subject fit
.venv\Scripts\python.exe scripts\run_nb039_offline_fit.py --subjects train --parity-with submissions\NB-037-session-recentered\weights.pt
.venv\Scripts\python.exe scripts\run_nb039_offline_fit.py --subjects dev
```

Package/replay of the 8-subject weights follows the `docs/08` procedure in a new
folder (`submissions/NB-039-8-subjects`), reusing NB-037's `submission.py`.

## Result

### NB-039a (completed 2026-11-01)

104 fits (8 held-out subjects x 13). Fold means (draws averaged within a fold):
`tracks/bci_decoding/outputs/NB-039/results_nb039_subject_count.csv`.

| Training subjects k | Mean LOSO cell-mean | vs k = 7 (paired) | k = 7 better in |
|---:|---:|---:|:---:|
| 2 | 0.4571 | -0.0837 (SE 0.0155) | 8/8 |
| 4 | 0.4938 | -0.0470 (SE 0.0089) | 8/8 |
| 6 | 0.5339 | -0.0069 (SE 0.0049) | 4/8 |
| 7 (plain LOSO = NB-036 primary) | 0.5408 | – | – |

Steps: 2 -> 4 `+0.037`, 4 -> 6 `+0.040`, 6 -> 7 `+0.007` (SE 0.005).

Pre-declared reading: the curve is non-decreasing from k = 2 to 7 and the 6 -> 7
step (`+0.007`) is not below `-0.01`, so **more subjects help**. Proceed to
NB-039b.

Findings:

- Training-subject count is a real lever at this scale: about `+0.02` per added
  subject between k = 2 and 6, and every k beats the one below on the fold means.
- The curve is flattening. The last step is `+0.007` and favours k = 7 in only
  4 of 8 folds, so 6 -> 8 subjects is more plausibly worth `+0.01` to `+0.02`
  than another `+0.04`. This extrapolation is from one noisy step (SE `0.005`)
  and a curve shape, not a measurement.
- Per held-out subject the benefit is uneven (subject 5: `0.579` -> `0.611`;
  subject 1: `0.546` -> `0.556`; subject 0: `0.522` -> `0.516`); subjects 2, 4
  and 9 stay at or below `0.45` at any k, so extra data does not rescue them.
- Fold-level k = 6 averages four random subsets and k = 7 is a single fit, so
  the 6 -> 7 comparison carries a little extra noise from subset choice.

### NB-039b (completed 2026-11-01)

- **Parity gate: PASS.** `--subjects train` against NB-037's `weights.pt`: masks, indices
  and `feature_scale` identical; `m_train`, standardizer and head differ by at most
  `6.9e-8` absolute (`classifier.weight` relative `1.2e-6`). The offline path reproduces
  the solver's fit.
- **8-subject fit:** `--subjects dev` (1,900 windows, 8 subjects, 10 sessions),
  `weights_dev/weights.pt`, SHA-256
  `1325D2D567FB2476D14346C9ECAEA5C5CCFAE4E9394FDE91D50F67F2F5CB3FB6`. Training accuracy
  `1.0000`, as for the 6-subject model.
- **Package:** `submissions/NB-039-8-subjects/` (NB-037's `submission.py`, unchanged,
  SHA-256 `6642318E...ADA9`, plus the 8-subject weights); ZIP
  `submissions/NB-039-8-subjects.zip`, 296,492 bytes, SHA-256 `F1DCBE729D196B8215FF8EE51D7628DD2BB95D89D69778B53DA08EE3D3A3C94B`, root
  entries `submission.py` and `weights.pt`.
- **Inference-only replay** (`benchopt_run_2026-11-01_15h34m11`, `training=False`):

| Model (training subjects) | Cell-mean | Session mean | Pooled BA | Accuracy |
|---|---:|---:|---:|---:|
| NB-037 (6) | 0.515352 | 0.514627 | 0.514442 | 0.513907 |
| **NB-039 (8)** | **0.505758** | 0.505218 | 0.505160 | 0.504636 |
| difference | -0.009594 | -0.009409 | -0.009282 | -0.009271 |

### Acceptance, applied

- Official cell-mean >= `0.505`: `0.5058`. **Pass, by `0.0008`.**
- NB-039a read "more subjects help": yes. **Pass.**

By the pre-declared rule the 8-subject model is acceptable. It is **not** an
improvement on this evidence: the like-for-like A/B moved the wrong way,
`-0.0096`, where the learning curve suggested `+0.01` to `+0.02`.

### Interpretation

- The gap is within what four test sessions (two subjects) can produce: the
  per-fold SD of the LOSO scores is `0.12`, and the 6 -> 7 step in NB-039a was
  `+0.007` with SE `0.005` and favoured the larger set in only 4 of 8 folds. The
  A/B can neither confirm nor refute a small subject-count effect.
- It is the public test split's third use (NB-036, NB-037, now this A/B). The
  only comparisons that count for selection remain LOSO.
- The two pieces of evidence point in opposite directions and are both weak:
  LOSO says more subjects help (diminishing returns); the stream says
  `-0.0096`.

## Decision

- **Keep NB-037 as the candidate of record.** It is the better verified number
  (`0.5154`) on the only held-out public data, the 8-subject model is no
  demonstrated improvement, and the expected gain is small in either direction.
- **Do not run NB-039c** (the all-10-subject fit): its justification was a
  positive A/B, it cannot be scored locally, and the expected gain is about
  `+0.01`. Revisit only if a later change makes the final-fit question worth its
  unverifiability.
- Keep the NB-039 package, offline-fit script and parity gate: the offline path
  is verified and reusable for any future retraining on cached covariances.
- Subject count is not the route to a large gain: the curve is flattening.
