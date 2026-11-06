# NB-058 — causal temporal-logit centering

Status: completed; not promoted.

The multi-scale temporal encoder may retain session-wide output bias after
window-local normalization. NB-058 estimates the temporal-logit mean from the
current and preceding unlabeled windows of each session, shrunk to the source
logit mean with 30 pseudo-windows, then removes a fixed fraction of that drift.
State resets between sessions; no labels or future target windows are read.

Screen gamma = 0.25, 0.50, and 1.00 against the frozen NB-054 blend across all
eight LOSO folds. A variant must clear +0.015 paired with 6/8 folds, then pass
the P10 chronological guard.

Result: gamma=1 was best at 0.595087 versus matched unadapted 0.583961
(+0.011127; 6/8 folds), below the +0.015 gate. It was advanced provisionally
at user direction, but NB-059 reduced P10 session 2 from 0.664711 to 0.642238.
Do not deploy causal temporal-logit centering.
