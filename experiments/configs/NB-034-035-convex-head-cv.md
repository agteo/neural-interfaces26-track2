# NB-034 / NB-035 — convex heads and tangent space, leave-one-subject-out CV

Status: **completed** (26 configs: 22 all-band + 4 band ablations).
Run manually on 2026-11-01; no promotion.

## Question

With seed-trained AdamW removed, how much do the head (L2 logistic regression,
shrinkage LDA), PCA, geometry (log-Euclidean vs. tangent space at the
training Riemannian mean) and the choice of frequency bands matter for the OAS
filter-bank covariance features?

## Protocol

- Inputs: per-window, per-band OAS covariances cached by
  `scripts/cache_oas_covariances.py`
  (`tracks/bci_decoding/outputs/NB-034/oas_cov.npz`, 7 bands x 41 x 41;
  1,521 train / 379 val / 755 test windows). Seed 33 loaders.
- Development set: train + val = 1,900 windows, 8 subjects
  (0,1,2,4,5,6,7,9), classes balanced (636/634/630).
- Selection metric: leave-one-subject-out (LOSO) mean of per-subject
  official cell-mean balanced accuracy (cells = stream x context).
- `public_test_cell_mean`: fit on all 8 development subjects, score the public
  test split (subjects 3, 8). Single check per config, not for selection.
- Features standardized on training data; tangent reference is the training
  fold's Riemannian mean, recomputed per fold. PCA (when used) fit on training
  fold only.
- Script: `scripts/run_nb034_convex_head_cv.py`; output
  `tracks/bci_decoding/outputs/NB-034/results_nb034.csv` (per-fold scores
  included).

## Results (all 7 bands)

| Features | Head | PCA | LOSO cell-mean | LOSO fold SD | Public test |
|---|---|---|---|---|---|
| logeuc | LR C=0.0003 | – | 0.4811 | 0.105 | 0.3873 |
| logeuc | LR C=0.0003 | 64 | 0.4798 | 0.130 | 0.3649 |
| logeuc | LR C=0.001 | – | 0.4868 | 0.099 | 0.4084 |
| logeuc | LR C=0.001 | 64 | 0.4895 | 0.127 | 0.3584 |
| logeuc | LR C=0.003 | – | 0.4848 | 0.102 | 0.4040 |
| logeuc | LR C=0.003 | 64 | 0.4906 | 0.130 | 0.3585 |
| logeuc | LR C=0.01 | – | 0.4842 | 0.100 | 0.4053 |
| logeuc | LR C=0.01 | 64 | 0.4904 | 0.128 | 0.3585 |
| logeuc | LR C=0.1 | – | 0.4822 | 0.097 | 0.4079 |
| logeuc | LR C=0.1 | 64 | 0.4902 | 0.127 | 0.3598 |
| logeuc | shrinkage LDA | 64 | 0.4800 | 0.120 | 0.3658 |
| tangent | LR C=0.0003 | – | 0.4941 | 0.128 | 0.3884 |
| tangent | LR C=0.0003 | 64 | 0.4601 | 0.107 | 0.3675 |
| tangent | LR C=0.001 | – | 0.4991 | 0.126 | 0.4169 |
| tangent | LR C=0.001 | 64 | 0.4620 | 0.106 | 0.3711 |
| tangent | LR C=0.003 | – | 0.4926 | 0.125 | 0.4383 |
| tangent | LR C=0.003 | 64 | 0.4611 | 0.107 | 0.3685 |
| tangent | LR C=0.01 | – | 0.4893 | 0.118 | 0.4448 |
| tangent | LR C=0.01 | 64 | 0.4600 | 0.111 | 0.3672 |
| tangent | LR C=0.1 | – | 0.4835 | 0.115 | 0.4409 |
| tangent | LR C=0.1 | 64 | 0.4629 | 0.112 | 0.3672 |
| tangent | shrinkage LDA | 64 | 0.4610 | 0.098 | 0.3842 |

## Band ablations (LR C=1e-3, no PCA)

| Bands | Features | LOSO cell-mean | LOSO fold SD | Public test |
|---|---|---|---|---|
| no_45_70 | logeuc | 0.4883 | 0.108 | 0.4100 |
| no_45_70 | tangent | 0.4946 | 0.112 | 0.4310 |
| no_1_4 | logeuc | 0.4833 | 0.119 | 0.3853 |
| no_1_4 | tangent | 0.4674 | 0.116 | 0.3820 |

`no_45_70` drops the 45--70 Hz band; `no_1_4` drops the 1--4 Hz band. The
all-band references at the same head are log-Euclidean `0.4868` and tangent
`0.4991`.

## Findings

1. **Regularization strength is not the lever.** Log-Euclidean LOSO stays
   within 0.481--0.487 (no PCA) for C = 3e-4 to 0.1; tangent within
   0.484--0.499, peaking at C=1e-3. The old seed variance was optimizer noise,
   not an under-regularized head; a deterministic head removes it but does
   not by itself raise accuracy.
2. **Fold noise dominates.** Per-subject scores range from about 0.34 to 0.67
   (SD 0.10--0.13). Every no-PCA config sits at 0.48--0.50; differences of
   about 0.01 are inside this.
3. **Tangent vs. log-Euclidean is unresolved.** At C=1e-3 tangent is
   `0.4991` vs. `0.4868`: mean paired fold difference +0.012, SE 0.024. The
   effect is subject-dependent (much worse on subject 1, much better on
   subject 5). Tangent LOSO also falls steadily as C grows past 1e-3.
4. **PCA to 64 components does not help.** Log-Euclidean is flat (about
   +0.005 LOSO); tangent drops about 0.03--0.04 (all tangent+PCA64 configs
   are 0.460--0.463). The public test also falls for PCA64. Larger k or
   another reduction is untested.
5. **Shrinkage LDA (PCA64) is no better** than LR with the same PCA
   (`0.4800` logeuc, `0.4610` tangent).
6. **Band ablations are neutral to harmful, none significant.** Dropping
   45--70 Hz changes LOSO by +0.001 (logeuc) and -0.005 (tangent), i.e. the
   band can be removed at no measurable cost. Dropping 1--4 Hz changes it by
   -0.004 (logeuc) and -0.032 (tangent); keep that band.
7. **The public test split is not a usable selector.** It has 2 subjects and
   4 streams and ranks configs differently from LOSO: for tangent no-PCA
   LR, LOSO falls as C grows (0.499 -> 0.484) while the public test rises
   (0.417 -> 0.441). Its best value (0.4448) is not an improvement signal.

## Limitation

We did not run the deployed AdamW head (30 epochs) under the same LOSO
folds, so these results show that the convex heads are *not distinguishable
from each other*, but not whether they beat the head we submitted. On the
public test split the convex heads score 0.36--0.44 against the AdamW OAS
seeds' 0.430--0.452, which does not suggest a gain.

## Decision

No promotion and no package. Do not use PCA64. Working head for later
experiments: LR with C = 1e-3 (no PCA). Head and geometry tuning has
saturated at about 0.49 +/- 0.10 LOSO, so the next gain has to come from the
cross-subject / cross-session shift itself: proceed to NB-036 (label-free,
causal Riemannian re-centering within a session), using LOSO with paired
folds against the log-Euclidean LR C=1e-3 baseline (`0.4868`). Optionally
drop the 45--70 Hz band there, since it costs nothing and shrinks the
feature set.

## Commands (as run)

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
.venv\Scripts\python.exe scripts\run_nb034_convex_head_cv.py --bands all7
.venv\Scripts\python.exe scripts\run_nb034_convex_head_cv.py --bands no_45_70,no_1_4 --heads lr:0.001 --pcas 0
```
