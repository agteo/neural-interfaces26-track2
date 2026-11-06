# NB-060 — group-OOF stacked covariance-temporal fusion

Status: completed; feasibility failed.

NB-054's 65/35 blend is fixed and validated, but cannot exploit subject-specific
differences in component confidence. NB-060 fits a six-input logistic stacker
on covariance and temporal class probabilities. Its source training features
are generated with three-fold participant-group OOF predictions, so no example
is scored by a model that trained on its participant.

The outer evaluation remains LOSO. The primary stacked rule must beat the
fixed blend by +0.015 paired with 6/8 folds, then pass P10.

Result: the first held-out-subject feasibility run scored 0.512433 versus
0.574597 for the fixed blend. Close this stacking formulation without further
folds.
