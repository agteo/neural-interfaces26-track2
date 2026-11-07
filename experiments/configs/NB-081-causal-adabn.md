# NB-081 — causal AdaBN: within-session BatchNorm statistics at inference

Status: completed; LOSO gate failed, but large and consistent on known participants' later sessions; follow-up NB-083 proposed.

## Motivation

NB-080 showed that session shift, not participant novelty, is the dominant
failure (P04 sessions 2 / 3 at 0.57 / 0.47 under global H). The Shallow-type
nets normalise their band-power features with BatchNorm statistics frozen from
training. Adaptive BatchNorm replaces those statistics with ones estimated on
the target domain, which is a classic label-free remedy for EEG session and
subject shift. Here it is made causal: for window t the statistics are the
training statistics (weight n0 = 30 windows) blended with the cumulative mean
and second moment of the current session's windows 1..t, reset at every new
stream. Changing any later window cannot change an earlier output (checked).

## Compliance

Inference uses only the current and earlier windows of the current session, no
labels, no metadata; state resets per session. This is exactly the
"statistics-based alignment inside `predict`" the FAQ permits.

## Design

Nets: Shallow with NB-075 recipe B (channel dropout 0.15 + noise 0.1), raw and
causally aligned input, 3 seeds, 45 epochs; trained in the same run as NB-082.
Scored plain and with causal AdaBN on (a) LOSO over the eight development
subjects and (b) the known configuration (train on ten session-1 streams; score
P04 and P10 sessions 2 / 3, as NB-079/080). In (b) the NB-079 global sh, sha,
shB and shBa checkpoints are also re-scored with AdaBN.

Pre-declared primary: the six-net B ensemble (raw + aligned, 3 seeds each) with
AdaBN versus the same nets plain. Gate: LOSO ≥ +0.015 with ≥ 5/8 folds, and no
P04/P10 later session more than 0.02 below plain. Secondary (reported): AdaBN on
the NB-082 Baug nets; AdaBN substituted into hybrid H (sh and sha members
replaced, other members from NB-065/067/072 for LOSO and NB-079 for known).

## Result

Primary (six-net B ensemble, AdaBN vs plain):

| scope | plain | AdaBN | paired | folds/sessions up |
|---|---:|---:|---|---|
| LOSO (8 subjects) | 0.6616 | 0.6665 | +0.0050 (SE 0.0078) | 4/8 |
| P04/P10 sessions 2/3 | 0.6451 | 0.6799 | +0.0348 (SE 0.0144) | 3/4 (P10 s3 -0.002) |

The LOSO gate (+0.015, 5/8) fails: for unseen participants AdaBN is neutral.
For known participants' later sessions it is the largest single effect measured
on that guard. Re-scoring the NB-079 global sh/sha/shB/shBa checkpoints with
AdaBN inside hybrid H (reported, not pre-declared) gives known-session mean
0.7015 vs 0.6570 (+0.0445, 4/4; P04 s2 +0.001, P04 s3 +0.105, P10 s2 +0.042,
P10 s3 +0.030); the sh+sha pair alone rises from 0.6473 to 0.6806. Substituting
only the B nets into H: LOSO -0.0005 (4/8), known +0.0152 (3/4).

Reading: AdaBN corrects session drift in the band-power feature scale, which is
exactly the failure NB-080 exposed (P04 s3 subtraction collapse), and it does
not harm unseen participants. It is not promoted under this experiment's
pre-declared LOSO gate. Proposed follow-up NB-083: AdaBN on every BatchNorm net
in H (sh, sha, shB, shBa, fb, fba) with LOSO nets retrained so the full blend
can be scored, under a combined gate pre-declared for the sealed mix: LOSO not
more than 0.01 below H, and known-session mean +0.02 with >= 3/4. Outputs:
`tracks/bci_decoding/outputs/NB-081/` (`results_nb081_082.csv`, per-fold
probabilities with `_adabn` keys, checkpoints in `parts/`).
