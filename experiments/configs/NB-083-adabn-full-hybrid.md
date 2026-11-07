# NB-083 — causal AdaBN on every BatchNorm net in hybrid H

Status: completed; combined gate PASSED (narrowly on LOSO); promoted to package NB-084.

## Motivation

NB-081 showed causal AdaBN is neutral for unseen participants (LOSO +0.005) and
lifts known participants' later sessions by +0.035 (Shallow pair) to +0.045
(hybrid H with AdaBN on four net families, 4/4). The sealed test is half known
later sessions, so a LOSO-only gate cannot see this effect. NB-083 scores the
whole hybrid H with AdaBN on all six BatchNorm families (sh, sha, shB, shBa,
fb, fba; ms/msa use GroupNorm and are unchanged) under a gate declared for the
sealed mix.

## Compliance

As NB-081: inference uses only the current and earlier windows of the current
session, no labels, no metadata; the running statistics reset at every new
stream. FBNet has two BatchNorm layers; both are adapted causally in sequence.
The fitted weights are unchanged, so this is an inference-only change to the
NB-074 package if promoted.

## Design

- LOSO (8 development subjects): retrain sh, shB, fb on raw and aligned input,
  3 seeds each (18 nets per fold, 45 epochs, NB-065/067 hyper-parameters), and
  score each plain and with AdaBN. covbal, ms, msa come from the saved
  NB-065/072 fold probabilities. H_plain uses the retrained nets plain; H_adabn
  the same nets with AdaBN. The original H (0.6719) is reported as a second
  reference.
- Known configuration (train on ten session-1 streams; P04/P10 sessions 2/3
  held out): the NB-079 global checkpoints are re-scored plain and with AdaBN;
  covbal, ms, msa from NB-079.
- AdaBN prior n0 = 30 (pre-declared, as NB-081). n0 = 10 and 100 are reported
  as sensitivity only.

## Pre-declared gate (combined, for the sealed mix)

Promote H_adabn (n0 = 30) if both hold, paired against H_plain from the same nets:
1. LOSO mean not more than 0.01 below H_plain.
2. Known-session mean (P04 s2, P04 s3, P10 s2, P10 s3) at least +0.02 above
   H_plain, improving at least 3 of 4 sessions.
If promoted, NB-074 is re-packaged with AdaBN inside `predict` and the package
replayed locally; the public-stream score is not read.

## Result

Hybrid H with the retrained BatchNorm nets (H_plain) versus the same nets with
causal AdaBN (n0 = 30), paired:

| scope | H_plain | H_adabn30 | paired | up |
|---|---:|---:|---|---|
| LOSO (8 subjects) | 0.6761 | 0.6671 | -0.0090 (SE 0.0076) | 2/8 |
| P04/P10 sessions 2/3 | 0.6570 | 0.6956 | +0.0386 (SE 0.0216) | 3/4 |

Gate: LOSO -0.0090 >= -0.01 (pass, narrowly); known +0.0386 >= +0.02 with 3/4
(pass; P04 s2 -0.020, P04 s3 +0.082, P10 s2 +0.053, P10 s3 +0.040). PASS.
Sensitivity (reported, not selected): n0 = 10 gives LOSO -0.0041 / known
+0.0401 (3/4); n0 = 100 gives LOSO -0.0055 / known +0.0405 (4/4). All three
priors agree in direction; n0 = 30 stays as pre-declared. The LOSO cost is
concentrated in subject 1 (-0.052); the other seven folds are within +/-0.025.
H_plain from the retrained nets (0.6761) reproduces the original H (0.6719)
within seed noise. The six BatchNorm families alone: LOSO 0.6470 -> 0.6565,
known 0.6378 -> 0.6793.

Decision: promote. NB-084 re-packages NB-074 with AdaBN inside `predict`
(weights unchanged). The run was interrupted once by the system memory reaper
and resumed from checkpoints (no effect on results). Outputs:
`tracks/bci_decoding/outputs/NB-083/` (`results_nb083.csv`, per-fold probabilities,
checkpoints in `parts/`).
