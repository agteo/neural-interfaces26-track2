# NB-057 — fixed multiscale-temporal seed ensemble

Status: running.

NB-054's temporal component is learned from only about 1,700 source windows
per LOSO fold. NB-057 averages the probabilities from three independently
seeded copies of that *unchanged* model (seeds 5400+subject, +17, +34), then
uses the frozen 65% covariance / 35% temporal probability blend.

Evaluate all eight LOSO folds. The primary is the three-seed blend against the
NB-054 single-seed blend and covariance-only baseline. Promotion requires a
paired improvement of at least +0.015 over the already-promoted NB-054 blend,
with 6/8 folds improved; otherwise retain the lighter one-model candidate.
