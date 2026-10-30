# NB-023 — CTNet–REVE validation complementarity audit

## Question

Do the retained CTNet ensemble and best individual REVE checkpoint make enough
different validation errors to justify building one carefully engineered
cross-preprocessing late-fusion evaluation?

## Fixed design

- CTNet side: NB-004/005/006 under the registered CTNet preprocessing; mean
  of their softmax probabilities.
- REVE side: NB-018 only, under the registered REVE preprocessing and full
  `BrainModule` restoration.
- Data scope: validation loaders only. The public-test loader is never opened.
- Alignment guard: abort unless the complete validation target sequence is
  exactly identical across native CTNet and REVE loaders.
- Diagnostics: individual/fused validation balanced accuracy, prediction
  agreement, exclusive-correct fractions, and an oracle complementarity upper
  bound.
- Candidate rule, if promoted: a fixed 50:50 mean of the two family
  probability vectors. This audit does not run that candidate on public test.

## Commands

```powershell
python scripts\run_nb023_cross_family_audit.py --preflight
python scripts\run_nb023_cross_family_audit.py
```

## Gate

Prepare a single cross-family public evaluation only if target alignment passes,
the equal-probability validation fusion exceeds NB-018's validation score, and
both families have material exclusive-correct examples. Otherwise retain
NB-018 and do not build a cross-preprocessing submission path.

## Result

Target alignment passed exactly. CTNet's validation balanced accuracy was
`0.4668583`; NB-018 REVE's was `0.5732617`; and the predeclared equal
probability fusion was `0.5572429`. Although agreement was only `0.4116095`
and the oracle-either-correct upper bound was `0.7576761`, the fusion missed
the fixed promotion gate. Keep NB-018 and do not run this uncalibrated
cross-family fusion on the public split.
