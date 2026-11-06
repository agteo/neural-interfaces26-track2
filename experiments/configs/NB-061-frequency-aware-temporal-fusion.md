# NB-061 — frequency-aware temporal–spatial fusion

Status: completed; feasibility failed.

Replace NB-054's raw multi-scale temporal branches with fixed EEG frequency
bands followed by learned temporal and spatial depthwise-separable filters.
The covariance path and its causal re-centering stay unchanged; only the
temporal component changes. This tests whether explicitly preserving spectral
structure yields a temporal signal that is both stronger and more stable.

Run a two-subject feasibility screen first, then all eight LOSO folds only if
both are non-negative. The frozen probability fusion remains 65% covariance /
35% temporal. Promotion requires +0.015 paired with 6/8 folds and P10 guard.

Result: subject 0/1 fusion scores were 0.568716/0.570856. Both exceed
covariance-only but are below the established raw multi-scale temporal fusion
on their corresponding folds. Close this representation without full LOSO.
