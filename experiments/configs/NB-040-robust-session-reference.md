# NB-040 — robust causal session reference (LOSO only)

Status: **completed (2026-11-05); not promoted**.

Result: base reproduced `0.540801`; primary `huber_q99` scored `0.541899`
(paired `+0.001098`, SE `0.000919`, 2/8 folds), failing the `+0.015` and 6/8
gates. Diagnostic `huber_q95` scored `0.544085` (`+0.003284`, 5/8). Retain
NB-037 and close the robust-reference-cap formulation.

## Question

Does a source-calibrated cap on unusually large covariance-reference updates
improve the NB-036/037 causal re-centering model's cross-subject performance?

The current reference gives every window equal influence. A transient artifact
or abrupt non-task covariance shift can therefore affect every later prediction
in the session. This test changes only that update mechanism.

## Fixed base

- Cache: `tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz`.
- Development data: the 1,900 train-plus-validation windows from subjects
  `0, 1, 2, 4, 5, 6, 7, 9`, in acquisition order.
- Evaluation: leave-one-subject-out, official cell-mean balanced accuracy, and
  the same eight paired folds as NB-036 and NB-038.
- Model: seven OAS filter-bank covariances, affine-invariant causal whitening,
  `n0=30`, standardized upper triangle, and multinomial LR with `C=1e-3`.
- The CV script must not load, score, or report public-test features or labels.

`base` must reproduce NB-036's LOSO result within `0.002`; otherwise the run is
invalid and no robust result is interpreted.

## Update under test

For band `b`, let `m_(t-1,b)` be the prior log-domain reference and `L_(t,b)`
the matrix log of the current OAS covariance. The base update is:

```text
m_t = m_(t-1) + (L_t - m_(t-1)) / (n0 + t)
```

For each LOSO fold, replay base causal updates over training-subject sessions
only. For each band, collect
`d_(t,b) = ||L_(t,b) - m_(t-1,b)||_F / sqrt(41)` and set `s_b` to its source
quantile (with a `1e-12` floor). The robust update is:

```text
r_(t,b) = min(1, s_b / d_(t,b))
m_t = m_(t-1) + r_t * (L_t - m_(t-1)) / (n0 + t)
```

Training and held-out sessions use the identical causal rule. Each session
starts at the fold training reference. Thresholds are fitted from training
subjects only; inference reads the current window once and no future window.

## Variants

| Variant | Source scale | Role |
|---|---:|---|
| `base` | No cap | Reproduction control |
| `huber_q99` | 99th percentile | **Pre-declared primary** |
| `huber_q95` | 95th percentile | Diagnostic only |

The 99th percentile is the primary because it rejects rare large deviations
while retaining ordinary session drift. `huber_q95` cannot be promoted even if
it scores higher.

## Required outputs

Write atomically under `tracks/bci_decoding/outputs/NB-040/`:

- `results_nb040.csv`: paired fold scores, LOSO mean and SD, per-session/pool
  cap rate, mean cap multiplier, and accuracy plus cell-mean BA for positions
  `<20` and `>=20`;
- `oof_<variant>.csv`: original row, subject, stream, context, class,
  position-in-session, prediction, and class probabilities.

The base out-of-fold file is reserved for a later diagnostic audit; it must not
be used to tune this test's parameters.

## Adoption rule

Adopt `huber_q99` only when all conditions hold versus `base` on the same
eight folds:

1. paired mean LOSO cell-mean gain is at least `+0.015`;
2. at least 6 of 8 folds improve;
3. paired standard error is at most `0.010`;
4. the base reproduction gate passes; and
5. causal ordering, `reset_state()`, and `copy.deepcopy` pass the compliance
   checklist.

Otherwise retain NB-037 and close this robust-cap formulation. Do not promote
`huber_q95`. A promoted primary is frozen before one official-stream integration
replay and packaging; that replay cannot override the LOSO decision.

## Implementation and verification

Implement as `scripts/run_nb040_robust_session_reference_cv.py`. Before the
full run, add a causal-order check: modifying a future window must not change
an earlier feature or prediction. The update is label-free, resets at session
boundaries, and adds no learned target-domain parameter. Check the final solver
against `docs/04-track2-compliance-checklist.md` before packaging.
