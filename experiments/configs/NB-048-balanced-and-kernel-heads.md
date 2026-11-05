# NB-048 — balanced and nonlinear heads on causal covariance features

Status: **completed (2026-11-05); subject-balanced lead only**.

Result: base reproduced 0.5408. Subject-balanced LR scored 0.5513 (`+0.0105`,
5/8 folds); session-balanced LR scored 0.5421; PCA-128 RBF SVC scored 0.4971.
The subject-balanced result is below the `+0.020` / 6-of-8 confirmation bar but
is the only positive lead, so it proceeds to a P10 chronology guard.

This low-resource screen retains NB-036's full causal OAS features (`n0=30`,
seven bands) and compares only three fixed heads over the same eight LOSO folds:

| Variant | Head | Purpose |
|---|---|---|
| `base_lr` | LR, `C=1e-3` | Reproduction control |
| `subject_balanced_lr` | Same LR, inverse-subject source weights | Test whether repeated participant sessions dominate source fitting |
| `pca128_rbf_svc` | Standardize, PCA-128, RBF SVC `C=1` | Low-capacity nonlinear decision boundary |

The public-test cache is not read. This is an exploratory screen: a variant is
only eligible for an independently pre-registered confirmation if it improves
the base by at least `+0.020` in at least 6/8 folds.
