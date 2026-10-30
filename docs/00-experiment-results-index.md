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
| NB-005 | PROTEUS / subject-disjoint public proxy | CTNet, seed 34 | completed | `test/bal_acc_stream_mean = 0.36059` | CTNet replication supports promotion |
| NB-006 | PROTEUS / subject-disjoint public proxy | CTNet, seed 35 | completed | `test/bal_acc_stream_mean = 0.35474` | CTNet three-seed series complete |
| NB-007 | PROTEUS / subject-disjoint public proxy | CTNet → EEGNet distillation | completed | `test/bal_acc_stream_mean = 0.29878` | negative online-teacher pilot; test cached-logit ablations |
| NB-008 | PROTEUS / subject-disjoint public proxy | EEGNet, KD weight 0 | completed | `test/bal_acc_stream_mean = 0.29472` | harness control |
| NB-009 | PROTEUS / subject-disjoint public proxy | CTNet → EEGNet, cached logits | completed | `test/bal_acc_stream_mean = 0.29871` | +0.40 points vs. control; not above NB-001 |
| NB-010 | PROTEUS / subject-disjoint public proxy | CTNet → EEGNet, cached logits | completed | `test/bal_acc_stream_mean = 0.28414` | worse at KD weight 0.2; close KD-weight branch |
| NB-011 | PROTEUS / subject-disjoint public proxy | CTNet ensemble → EEGNet | ready | pending | stronger-teacher logit screen |
| NB-012 | PROTEUS / subject-disjoint public proxy | CTNet ensemble → EEGNet | gated | pending | add feature supervision after NB-011 |

## Current update — 2026-10-30

NB-011 and NB-012 completed at `0.28369` and `0.28499`, respectively. Neither
exceeded ordinary EEGNet seed 33 (`0.29919`), so the CTNet-to-EEGNet
distillation branch is closed. NB-013 is the next ready experiment: a direct,
inference-only three-checkpoint CTNet logit ensemble. The detailed learning
record is [`01-distillation-retrospective.md`](01-distillation-retrospective.md).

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
accuracy of `0.31477` and sample SD of `0.03613`.

CTNet's completed seed series (33/34/35) has a mean streamed balanced accuracy
of `0.35479` and sample SD of `0.00577`, a `0.04002` absolute mean improvement
over EEGNet. CTNet is the new public baseline. NB-007's fixed `T=2.0`,
KD-weight `0.5` online-teacher pilot did not improve matched EEGNet. The next
branch is cached-logit distillation ablations, beginning with a no-KD control.

## Sources of truth

- `experiments/ledger.csv` — compact machine-readable run record.
- `experiments/configs/NB-XXX.md` — human-authored design and result record.
- `experiments/direction.md` — research rationale and priorities.
- `experiments/plan.md` — commands and promotion criteria.

