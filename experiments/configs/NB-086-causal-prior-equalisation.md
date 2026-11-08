# NB-086 — causal class-prior equalisation on hybrid H + causal AdaBN

Status: completed; combined gate PASSED (primary raw gamma 1, n0 30: LOSO +0.0137 6/8, known +0.0309 4/4). Candidate for inference-only re-package (NB-087).

## Motivation

NB-085 located the loss of the NB-084 configuration in subject-specific class
collapse, not in a context or a drift along the session: LOSO mean predicted
class frequencies 0.33 / 0.29 / 0.38 (class 1 recall 0.59 vs 0.71), known
0.29 / 0.28 / 0.43; P04 loses class 1 (session 3 recall 0.16, predicted 5%),
P10 loses class 0 as an unseen subject (recall 0.11--0.15). An oracle per-cell
constant log-probability bias would reach 0.716 LOSO (+0.049, 11/16 cells)
and 0.772 known (+0.076, 7/8). The cue design is balanced, so a label-free
causal estimate of the per-session class-frequency skew is available at
inference.

NB-058 tried mean-logit centering on a single net (+0.011 LOSO, P10 s2
-0.0225) before alignment and AdaBN existed. This is a different estimator
(prior matching on fused probabilities) on a different base, and it is scored
on P04 as well as P10.

## Method (inference-only, within-stream, label-free)

Per stream, reset at every stream boundary. Running mean of the fused H
probabilities with a uniform prior of weight n0; the current window's
log-probabilities get `- gamma * log(3 * mean)` before the argmax.

- `raw`: running mean of unadjusted probabilities, current plus past.
- `fb`: running mean of adjusted probabilities of past windows (closed loop;
  the state is a 3-vector, so it cannot learn label noise as NB-078 did).

Grid: gamma in {0.5, 1.0, 1.5}, n0 in {10, 30, 100}, both estimators.

## Pre-declared primary and gate

Primary variant: `raw`, gamma = 1.0, n0 = 30. All others are sensitivity and
cannot be promoted from this run; a different variant would need a fresh
pre-declaration and run.

Combined gate against H_adabn30 (the NB-084 configuration), paired per unit:
1. LOSO mean not more than 0.01 below the reference;
2. P04/P10 later sessions mean at least 0.02 above, with at least 3/4 up.

Caveat recorded before running: the NB-085 oracle bound is fitted per cell
with labels on about 95 windows, so part of its gain is noise; a realised gain
of about half the oracle would be in line.

## Command

```powershell
python scripts/run_nb086_causal_prior_equalisation.py
```

Output: `tracks/bci_decoding/outputs/NB-086/results_nb086.csv`.
