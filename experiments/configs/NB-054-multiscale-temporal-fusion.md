# NB-054 — multi-scale temporal and causal-covariance fusion

Status: completed; promoted to P10 guard.

NB-053 found a small, non-promotable benefit from a 25% raw-temporal blend,
but its single-scale encoder was weak on its own. NB-054 replaces that encoder
with parallel 15-, 51-, and 101-sample depthwise temporal filters, then learns
a shared spatial mixer. It is window-local and state-free at inference.

Evaluate all eight development LOSO folds, with causal covariance as the
identical reference. Fixed blends of 15%, 25%, and 35% temporal probability
are screens, not target-fitted stacking. Promote only if one blend reaches a
paired +0.015 with at least 6/8 folds; otherwise close this raw-CNN branch.

Result: the predeclared 35% temporal blend won with LOSO 0.572617 versus
0.540801 covariance-only (paired +0.031816, SE 0.010645; 7/8 folds). The
temporal model alone was 0.463588. This clears the promotion gate; NB-055 is
the required chronological guard.
