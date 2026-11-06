# NB-071 — P10 guard for causal-aligned Shallow (NB-070)

Status: completed; guard FAILED on session 3.

Result (s2 / s3): unaligned Shallow 0.7033 / 0.8289; aligned Shallow 0.7404 /
0.7281; NB-067 0.7412 / 0.8338; NB-070 blend (aligned Shallow) 0.7457 / 0.7934.
Pre-declared limit: no session may drop >0.02 vs NB-067. Session 3 drops 0.0405,
so NB-070 is not promoted as a replacement. Hypothesis (untested, one
participant): whitening removes absolute spatial-power structure that persists
across a known participant's sessions. Next: hybrid with both aligned and
unaligned members, evaluated on LOSO and P10 from saved probabilities.
