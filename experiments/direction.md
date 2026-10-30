# Track 2 research direction

## North star

Decode one of three cued mental commands from streamed EEG windows while
generalising from a participant's earlier sessions to their later sessions.
The deployed model receives one window at a time and may adapt within a session
only; all state must reset before the next session.

## What the public data can and cannot tell us

The public PROTEUS release is the correct starting point for engineering and
architecture selection: it has the three commands, 41 EEG channels, 4-second
windows, and the competition preprocessing chain. NeuralBench evaluates it
with held-out subjects, however. The sealed competition tests a different
shift: later sessions for known participants. A public score is therefore a
development signal, not a prediction of the leaderboard.

## Direction 1 — lock down a reproducible baseline

The first promotion is operational, not a score claim:

```text
prepared PROTEUS cache
→ seed-33 retained EEGNet checkpoint
→ resolved configuration + environment record
→ recorded streamed balanced accuracy
```

Use `NB-001` for this baseline. Do not tune preprocessing or architecture
until its checkpoint and run record are preserved.

NB-001 completed with `test/bal_acc_stream_mean = 0.29919` and its preliminary
submission was accepted. The organizer's reported public EEGNet mean is 32.6%,
which is itself below the 33.3% constant-class reference. Therefore this
single seed is not a diagnosis: complete the unchanged seeds 34 and 35 before
altering the baseline.

## Direction 2 — measure variance before claiming improvement

The fixed EEGNet series is complete: seeds 33/34/35 yielded streamed balanced
accuracies of `0.29919`, `0.28905`, and `0.35608`, respectively (mean
`0.31477`, sample SD `0.03613`). Keep windowing, filtering, split, training
budget, and checkpoint-selection policy fixed for architecture comparisons.

## Direction 3 — test one hypothesis at a time

After the seed series, start with low-cost, contract-safe comparisons:

1. EEGNet data-normalisation or augmentation ablations applied inside the
   model, if their inference behaviour is fully reproducible.
2. A stronger spatial-temporal model (CTNet is the first official reference
   and now the public baseline).
3. Teacher–student distillation after CTNet's three-seed comparison: transfer
   frozen CTNet logits to an EEGNet student using hard-label cross entropy plus
   temperature-scaled KL loss. It targets generalization and compact inference,
   not faster training; see `experiments/configs/NB-007-distillation.md`.
4. A pretrained representation such as REVE only after the end-to-end baseline
   is stable and its preprocessing/checkpoint provenance is recorded.
5. Stateful within-session adaptation only with an explicit `reset_state()`
   design and a proof that no state crosses session boundaries.

CTNet has now completed its matched seed series at `0.35479 ± 0.00577`, above
EEGNet's `0.31477 ± 0.03613`. It is the active public performance baseline.
The full CTNet-to-EEGNet distillation branch is closed: NB-007 through NB-012
all failed to exceed the ordinary EEGNet seed-33 result (`0.29919`), with the
strongest ensemble-teacher attempt reaching only `0.28499`. Retain those runs
as negative results; do not tune this formulation further.

The next CTNet intervention is a no-training, direct logit ensemble of the
three retained CTNet checkpoints. It preserves the preprocessing and streamed
contract while testing whether independently seeded CTNets make complementary
errors. Promote it only if its public streamed result clears the individual
CTNet seed-series mean; otherwise keep the best single CTNet checkpoint as the
submission candidate and move to a separately predeclared CTNet ablation.

NB-013's three-member mean-logit ensemble reached `0.36700`; NB-015's equally
weighted addition of seed 36 fell to `0.36170`. Close the unweighted
add-a-seed branch. The next bounded CTNet test is a single validation-weighted
three-member ensemble (NB-016), with weights fixed solely from checkpoint
validation metadata. If it does not improve on NB-013, move to architecture
diversity rather than further public-test ensemble tuning.

For each candidate, run a seed-33 screen, then a matched confirmation, then
seeds 34 and 35 before promotion. Never select a model using the sealed split.

## Reproducibility rule

Every serious run needs a retained checkpoint, resolved config, package
versions, GPU/driver, elapsed time, metric, and exact code revision. Record
the outcome in `experiments/ledger.csv` and add the corresponding
`experiments/configs/NB-XXX.md` record before starting the next branch.

