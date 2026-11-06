# NB-078 — within-session pseudo-label adaptation of the covariance head

Status: completed; failed decisively; closed (grid not run).

The Track 2 contract allows label-free, causal, stateful adaptation inside a
session with a reset at every new session. The hybrid H fuses the covariance LR
head (0.40) with net ensembles (0.60). NB-078 co-trains: the fused prediction
supplies pseudo-labels, and the covariance LR head (session-adaptive features) is
periodically re-fit on source windows plus that session's confident
pseudo-labelled windows. Each window is predicted before it can enter the buffer
(causal); the head and buffer reset at each new session; no labels at inference.

Pre-declared primary: confidence >= 0.6, pseudo-window weight 3 (source weights
have mean 1), re-fit every 10 windows, LR C=1e-3 (warm start, <=100 iterations),
nets' contribution fixed at H (0.1 mean(ms, ms_a) + 0.5 mean(six band-power
ensembles) from saved NB-065/070/072 probabilities). Static reference: H.
Sensitivity grid (reported, not selected on): threshold {0.5, 0.7} x weight
{1, 3, 10}.
Gate: LOSO >= H (0.6719) + 0.015 with >=5/8 folds, then a P10 check (no session
more than 0.02 below H).

Result (primary thr 0.6, weight 3, refit every 10): LOSO 0.636500 vs static H
0.671900 (paired -0.0354, SE 0.0139; improved 1/8). Per-subject deltas: 0 -0.005,
1 -0.033, 2 -0.022, 4 -0.037, 5 -0.021, 6 +0.005, 7 -0.046, 9 -0.124. Windows added
per held-out subject 49--356; subject 9 (P10) added 356 and dropped most, which is
the confirmation-bias signature: errors enter the buffer and are re-learned. The
pre-declared sensitivity grid was not run: a strongly negative primary gives no
reason to expect a setting to turn positive, and tuning would select on noise.
