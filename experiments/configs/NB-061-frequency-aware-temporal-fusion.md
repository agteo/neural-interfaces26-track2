# NB-061 — frequency-aware temporal–spatial fusion

Status: planned.

Replace NB-054's raw multi-scale temporal branches with fixed EEG frequency
bands followed by learned temporal and spatial depthwise-separable filters.
The covariance path and its causal re-centering stay unchanged; only the
temporal component changes. This tests whether explicitly preserving spectral
structure yields a temporal signal that is both stronger and more stable.

Run a two-subject feasibility screen first, then all eight LOSO folds only if
both are non-negative. The frozen probability fusion remains 65% covariance /
35% temporal. Promotion requires +0.015 paired with 6/8 folds and P10 guard.
