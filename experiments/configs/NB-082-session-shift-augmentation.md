# NB-082 — session-shift augmentation for the Shallow nets

Status: completed; failed on both LOSO and known sessions; closed.

## Motivation

The nets see one session per participant (three for P04/P10) and overfit
(train accuracy about 1.0). NB-075 showed that channel dropout plus noise is the
one regulariser that helps (+0.025). Session shift changes the spatial mixing
(electrode placement, impedance, head position) and the timing of the mental
response. NB-082 simulates that during training so the nets learn features
that are invariant to it.

## Design

Recipe Baug = NB-075 B (channel dropout 0.15 + Gaussian noise 0.1 on the z-scored
input) plus, before z-scoring: a random spatial mixing matrix I + 0.1·G/√C with
G standard normal per sample, and a random circular time roll of up to ±24
samples (0.2 s). Raw and causally aligned input, 3 seeds, 45 epochs, same
optimiser as B. B nets are trained in the same run as the reference. Scored on
LOSO (eight development subjects) and the known configuration (P04/P10 sessions
2 / 3 held out), plain and with NB-081's causal AdaBN.

Pre-declared primary: six-net Baug ensemble versus six-net B ensemble, plain
inference. Gate: LOSO ≥ +0.015 with ≥ 5/8 folds, and no P04/P10 later session
more than 0.02 below B. Secondary (reported): Baug + AdaBN; Baug substituted
into hybrid H for the sh and sha members.

## Result

Primary (six-net Baug vs B, plain inference): LOSO 0.6518 vs 0.6616 (-0.0098,
SE 0.0088, 2/8); P04/P10 later sessions 0.6382 vs 0.6451 (-0.0069, 1/4). In H:
LOSO -0.0008 (3/8), known +0.0026 (2/4). With AdaBN on top, Baug matches B+AdaBN
(known 0.6808 vs 0.6799) but adds nothing. Random spatial mixing and time rolls
on top of channel dropout + noise do not simulate the real session shift; the
nets already have the invariances this augmentation provides. Closed.
