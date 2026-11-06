# NB-059 — P10 guard for causal temporal-logit centering

Status: completed; guard failed.

NB-058 γ=1 is provisionally advanced at user direction despite missing the
predeclared +0.015 LOSO gate: it gained +0.0111 with 6/8 folds. This guard
trains on non-P10 windows plus P10 session 1, then evaluates sessions 2 and 3.
It compares the unadapted matched temporal fusion to the same model with
current-and-past-only logit centering, reset per stream.

The adaptation may only remain active if it does not materially degrade either
later P10 session.

Result: it improves P10 session 3 (0.670903 to 0.680874) but materially harms
session 2 (0.664711 to 0.642238). The provisional NB-058 rule is rejected.
