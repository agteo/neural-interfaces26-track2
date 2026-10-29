# Track 2 experiment index

This is the portable index for Track 2 run status and conclusions. Large data,
NeuralBench caches, checkpoints, and raw job logs remain outside Git.

## Current experiment table

| ID | Dataset / split | Model | Status | Primary result | Decision |
|---|---|---|---|---|---|
| NB-000 | PROTEUS / NeuralBench debug proxy | EEGNet | completed | end-to-end Windows smoke test passed | proceed to retained public baseline |
| NB-001 | PROTEUS / subject-disjoint public proxy | EEGNet, seed 33 | completed | `test/bal_acc_stream_mean = 0.29919` | valid preliminary submission; continue the fixed-protocol seed series |
| NB-002 | PROTEUS / subject-disjoint public proxy | EEGNet, seed 34 | completed | `test/bal_acc_stream_mean = 0.28905` | retain checkpoint; run final fixed seed 35 |
| NB-003 | PROTEUS / subject-disjoint public proxy | EEGNet, seed 35 | completed | `test/bal_acc_stream_mean = 0.35608` | baseline seed series complete; screen CTNet at seed 33 |
| NB-004 | PROTEUS / subject-disjoint public proxy | CTNet, seed 33 | completed | `test/bal_acc_stream_mean = 0.34905` | promising screen; replicate CTNet at seeds 34 and 35 |

## Interpretation guardrails

- `Dreyer2026Proteus` is a public subject-disjoint development proxy, not the
  sealed competition split.
- The official task trains on earlier sessions and evaluates later sessions of
  the same participant; it forbids per-session recalibration.
- Use `test/bal_acc_stream_mean` for NeuralBench comparisons. It averages
  balanced accuracy across streamed subject/session cells.
- Do not promote an idea from one seed. First confirm it on seeds 33, 34, and
  35 with the dataset, split, budget, and preprocessing held fixed.

NB-001 is below the three-class constant-prediction reference (33.3%), but the
organizer's reported public EEGNet mean is also below chance (32.6%). One seed
cannot distinguish ordinary training variance from a regression; complete the
fixed-protocol seed-34/35 series before changing the baseline.

The completed EEGNet seed series (33/34/35) has a mean streamed balanced
accuracy of `0.31477` and sample SD of `0.03613`. The next predeclared
comparison is a CTNet seed-33 screen under the same data and evaluation setup.

## Sources of truth

- `experiments/ledger.csv` — compact machine-readable run record.
- `experiments/configs/NB-XXX.md` — human-authored design and result record.
- `experiments/direction.md` — research rationale and priorities.
- `experiments/plan.md` — commands and promotion criteria.

