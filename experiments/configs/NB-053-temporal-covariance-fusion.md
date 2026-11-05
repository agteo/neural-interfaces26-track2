# NB-053 — temporal + causal covariance fusion pilot

Status: completed; not promoted.

Purpose: test whether a compact, window-local temporal CNN contributes signal
that is complementary to the established causal OAS tangent-space classifier.
The pilot is a single LOSO subject screen. All features and models are fit on
source subjects only; fixed probability blends avoid target-fitted stacking.

Promotion requires a positive improvement over covariance on multiple LOSO
subjects, followed by the P10 session-transfer guard. A single favourable fold
is only feasibility evidence.

Result: covariance-only reproduced the NB-036 LOSO score (0.540801). The
strongest fixed blend, 75% covariance + 25% temporal, scored 0.548313
(paired +0.007511, SE 0.010985; 5/8 folds). Temporal alone was 0.410614.
This misses the +0.015 promotion threshold; do not run the P10 guard or add it
to a final fit. The result does establish modest complementarity, but a future
temporal branch needs a materially stronger representation rather than a
larger blend weight.
