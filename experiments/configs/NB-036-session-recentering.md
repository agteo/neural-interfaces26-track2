# NB-036 — label-free causal Riemannian re-centering within a session

Status: **completed** (run manually 2026-11-01). Primary passed all pre-declared rules.

## Question

Does re-centering each window on a running, label-free reference built from
the same session's earlier windows improve cross-subject LOSO accuracy of the
OAS filter-bank covariance model, and is the gain attributable to adaptation
rather than to a better static reference?

This differs from NB-024, which normalised the raw EEG signal for EEGNet. Here
the correction acts in the covariance (SPD) domain, the mechanism behind
Riemannian re-centering and TSMNet's domain-specific batch norm
(Kobler et al., NeurIPS 2022).

## Data facts established before design

Read from the NB-034 cache metadata (no model run):

- 14 sessions (streams): 10 in train+val (8 subjects; subject 9 has 3) and 4
  in the public test (2 subjects; subject 3 has 3). About 190 windows per
  session, 6 runs each, two interfaces (Graz, BrainHero) interleaved by run.
- **Classes are balanced inside every session** (about 63--67 per
  class, maximum within-session spread 3 windows; e.g. `[63, 64, 63]`). The
  balanced-prior assumption behind re-centering therefore holds on the public
  data. The OSPDIM-style label-shift concern does not apply here, but it could
  on the sealed set; do not generalise.
- The **train loader is shuffled** and carries no run number, so acquisition
  order is not recoverable from the NB-034 cache. val/test loaders are already
  in acquisition order. NB-036 therefore needs a cache that also stores the
  BIDS `run` of each window (`cache_oas_covariances.py` now writes
  `{split}_run`), and the script asserts its (run, onset) order matches the
  loader order for val/test.

## Method

Per session, windows are replayed in acquisition order (stream, run, onset).
For window `t`, with `L_s = logm(C_s)` for each band's OAS covariance:

```
m_t = (n0 * m_train + sum_{s<=t} L_s) / (n0 + t)
le: feature = upper(L_t - m_t)                       # tangent coordinates
ai: feature = upper(logm(W_t C_t W_t)), W_t = expm(-m_t / 2)   # whitening
```

- `m_train` is the log-Euclidean mean of the training fold's covariances and
  acts as a prior of `n0` pseudo-windows, so early windows fall back to the
  global reference.
- The reference uses the current and earlier windows of the same session only
  and is reset at every session. The head is standardised and trained on
  training sessions processed by the **identical** causal pipeline, so train
  and test features match.
- Head, folds, metric and bands are fixed to NB-034/035: LR C=1e-3, no PCA,
  all 7 bands, LOSO over subjects (0,1,2,4,5,6,7,9), official cell-mean
  balanced accuracy.

## Variants (8)

| Variant | Reference | Role |
|---|---|---|
| `none` | none (log-Euclidean) | baseline; reproduces NB-034 `0.4868` |
| `le_causal_n10`, `le_causal_n30` | running, tangent-coordinate centering | causal secondary |
| `ai_causal_n10`, `ai_causal_n30` | running, affine-invariant whitening | causal; **`ai_causal_n30` is the pre-declared primary** |
| `ai_static` | `m_train` only (no adaptation) | control: gain from adaptation vs. from the whitening reference |
| `le_oracle`, `ai_oracle` | whole-session mean (future included) | **non-causal diagnostic upper bounds, never submittable** |

`ai_causal_n30` is the primary because whitening is the standard Riemannian
re-centering and `n0 = 30` is about one sixth of a session, a conservative
prior. It is fixed now so selecting among four causal variants cannot inflate
the claim.

## Decision rules (pre-declared)

Promote the primary to a packaging candidate only if **all** hold, against
`none` on the same folds:

1. paired mean LOSO improvement >= `+0.03`;
2. at least 6 of 8 folds improve;
3. `ai_causal_n30` also beats `ai_static` (the gain comes from adaptation);
4. the oracle bound is not below the causal result by an implausible margin
   (a causal result above its own oracle suggests a bug).

Other causal variants that pass 1--3 are leads to replicate, not promotions.
If even the oracle variants show no gain, the cross-subject shift is not
spatial-reference drift; close the branch and do not build NB-037 on it.
The public test split (4 sessions, incl. subject 3's three) is a single
untouched check, never a selector. A passing candidate additionally needs
`docs/04-track2-compliance-checklist.md` review before packaging:
`predict` state (running sum of band logs and a count) must live on the
per-session model copy and be cleared by `reset_state()`.

## Cost and safety

- Cache regeneration repeats NB-034's loader pass (about the same time) and
  writes a second ~125 MB file; it does not touch the NB-034 cache.
- Scoring: 8 variants x (8 folds + 1 public-test fit), all with a single
  logistic regression; expect on the order of 20--30 minutes. Memory is
  roughly the NB-034 footprint plus ~130 MB of cached log-covariances.
- Both scripts are resumable: the cache script writes once at the end; the CV
  script appends one variant at a time, atomically.

## Commands (run manually)

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
$env:NEURALBENCH_EXTRACT_CPUS = "1"
.venv\Scripts\python.exe scripts\cache_oas_covariances.py --out tracks\bci_decoding\outputs\NB-036\oas_cov_run.npz
.venv\Scripts\python.exe scripts\run_nb036_session_recentering_cv.py
.venv\Scripts\python.exe scripts\run_nb036_session_recentering_cv.py --summary-only
```

## Result

Baseline `none` reproduced NB-034's log-Euclidean LR C=1e-3 exactly
(`0.4868`), confirming the new cache, ordering and folds.

| Variant | Causal | LOSO cell-mean | Fold SD | Paired d vs `none` | SE | Folds improved | Public test |
|---|---|---:|---:|---:|---:|:---:|---:|
| `none` | – | 0.4868 | 0.099 | – | – | – | 0.4084 |
| `le_causal_n10` | yes | 0.5307 | 0.124 | +0.0439 | 0.018 | 8/8 | 0.4855 |
| `le_causal_n30` | yes | 0.5306 | 0.119 | +0.0438 | 0.013 | 8/8 | 0.4701 |
| `ai_causal_n10` | yes | 0.5512 | 0.119 | +0.0643 | 0.016 | 8/8 | 0.5227 |
| **`ai_causal_n30` (primary)** | yes | **0.5408** | 0.122 | **+0.0540** | 0.015 | 7/8 | 0.5058 |
| `ai_static` | yes | 0.4942 | 0.125 | +0.0074 | 0.024 | 3/8 | 0.4249 |
| `le_oracle` | no | 0.5419 | 0.123 | +0.0551 | 0.021 | 8/8 | 0.4969 |
| `ai_oracle` | no | 0.5640 | 0.120 | +0.0771 | 0.022 | 8/8 | 0.5171 |

Per-fold scores are in `tracks/bci_decoding/outputs/NB-036/results_nb036.csv`.

### Decision rules, applied

1. Paired gain >= +0.03: `+0.0540` (SE 0.015, about 3.6 SE). **Pass.**
2. >= 6 of 8 folds improve: 7/8 (the exception is subject 0, `0.5156` vs.
   `0.5163`, a tie). **Pass.**
3. Beats `ai_static`: `0.5408` vs. `0.4942`; the static whitening
   reference alone gives only `+0.0074` (3/8 folds). The gain comes from
   within-session adaptation. **Pass.**
4. Causal does not exceed its oracle: `0.5408` <= `0.5640`. **Pass** (no
   sign of a leak or ordering bug).

### Findings

- This is the first change in the project that clears the noise: every
  re-centering variant gains `+0.04` to `+0.06` LOSO, improves 7--8 of 8
  folds, and the paired SE is small because the improvement is consistent
  across subjects (unlike the NB-034/035 head and geometry changes).
- Causal adaptation recovers most of the whole-session oracle: affine-invariant
  `+0.054` / `+0.064` (n0 = 30 / 10) against `+0.077`; tangent-coordinate
  `+0.044` against `+0.055`. Little is lost by using only past windows.
- Affine-invariant whitening beats tangent-coordinate centering by about
  `+0.01` to `+0.02` (n0 = 10, 30), not significant by itself.
- `n0 = 10` scores `0.0103` above `n0 = 30` (`ai`) and equal to it for `le`.
  Not distinguishable (paired SEs are larger than that); `ai_causal_n10` was
  **not** the pre-declared primary, so it is a lead, not the headline.
- Subject 1 recovers most (`0.4585` -> `0.5556`--`0.6125`) and subject 4
  barely moves (`0.3816` -> `0.3992`--`0.4051`): the correction helps most
  where the cross-subject shift is large.
- Public test (4 sessions, 2 subjects, never used for selection): the
  primary scores `0.5058` against `0.4084` for `none` and `0.430--0.452` for
  the deployed AdamW OAS seeds. The same direction as LOSO, with a larger gap.
  Read as supportive, not as a precise estimate.

### Caveats

- LOSO measures cross-subject generalisation. The sealed later-session shift
  is not measured here; session-level re-centering is the right mechanism for
  it, but its size there is unknown.
- Balanced classes within each session (3-window spread) are what make
  centering safe on the public data. If the sealed sessions are imbalanced,
  centering misaligns (label shift) and the gain may shrink.
- The reference blends a training mean through `n0` pseudo-windows, with the
  first windows of every session dominated by the prior. Early-window accuracy
  was not analysed separately.
- Four causal variants were tried; only the pre-declared primary is claimed.
- The deployed AdamW head has still not been scored under these LOSO folds, so
  the comparison to the submitted model rests on the public-test numbers.

## Decision

**Promote `ai_causal_n30` to a packaging candidate** (a lead, `ai_causal_n10`,
is worth one confirmatory comparison). It is still a CV result: before any
upload it needs (1) an implementation in a `Solver` whose per-session state
(running sum of the band log-covariances and a window count) lives on the model
copy and is cleared by `reset_state()`, (2) the `docs/04` compliance review, and
(3) the official Benchopt stream run, which is the first test of the real
`B = 1` streaming path. Next experiment: NB-037 (see `experiments/direction.md`).
