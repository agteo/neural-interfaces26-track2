# NB-047 — causal re-centered Riemannian class prototypes

Status: **completed (2026-11-05); not promoted**.

Result: Riemannian-distance LR scored 0.4657 and direct MDM 0.3969, both below
the 0.5408 base. Close the prototype-distance branch.

## Hypothesis

NB-046's learned 41-to-10 projection lost useful spatial information. Rather
than further neural capacity, retain all channels and replace the 6,027-feature
linear classifier with a low-parameter nonlinear SPD representation: affine-
invariant distances to bandwise class prototypes after the proven causal
session re-centering.

## Frozen protocol

Use NB-036's seven OAS covariances, causal log-domain session reference
(`n0=30`), eight LOSO folds, and official cell-mean balanced accuracy. Build
three affine-invariant Riemannian class means per band from source-session
causally re-centered covariances. Each window is represented by its 21
(7 bands × 3 classes) affine-invariant distances to those means.

The primary classifier is standardized multinomial logistic regression with
`C=1`. The direct mean-distance MDM rule is reported as a diagnostic only. No
public-test cache fields are read.

## Promotion

Promote the logistic distance model only if it gains at least `+0.020` over
NB-036's 0.5408, improves 6/8 folds, and has paired SE at most `0.015`.
Otherwise retain NB-045 and close this prototype branch.

## Command

```powershell
.venv\Scripts\python.exe scripts\run_nb047_causal_riemannian_mdm_cv.py
```
