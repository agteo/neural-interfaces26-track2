# NB-056 — all-public frozen multiscale-fusion final fit

Status: weights fitted; streaming wrapper pending.

Fit the NB-054 temporal architecture for 45 epochs with inverse-subject loss
weighting on every labelled public window. Fit the unchanged causal covariance
classifier on those same public labels. The deployed rule is fixed at 65%
covariance and 35% temporal **probabilities**. This is an integration fit, not
a model-selection experiment: no public score may modify architecture, seed,
epochs, or blend.

The all-public temporal fit completed on 2,655 windows from 10 participants
(training accuracy 0.73145). Matching covariance weights were fitted with the
existing deterministic all-public routine. These weights are not a validation
score; the remaining integration step is the self-contained streaming wrapper
and reset/deep-copy replay.
