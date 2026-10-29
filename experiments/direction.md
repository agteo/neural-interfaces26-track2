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

NB-001 completed with `test/bal_acc_stream_mean = 0.29919`. Retain it for the
first package/replay, but do not replicate it as a scientific baseline: it is
below the 33.3% constant-class reference. First verify the package, then
diagnose learning mechanics and compare against the official references.

## Direction 2 — measure variance before claiming improvement

Repeat the unchanged baseline on seeds 34 and 35. Compare mean and spread of
`test/bal_acc_stream_mean`; a single run is only a smoke-test-quality result.
Keep windowing, filtering, split, training budget, and checkpoint-selection
policy fixed during the series.

## Direction 3 — test one hypothesis at a time

After the seed series, start with low-cost, contract-safe comparisons:

1. EEGNet data-normalisation or augmentation ablations applied inside the
   model, if their inference behaviour is fully reproducible.
2. A stronger spatial-temporal model (CTNet is the first official reference).
3. A pretrained representation such as REVE only after the end-to-end baseline
   is stable and its preprocessing/checkpoint provenance is recorded.
4. Stateful within-session adaptation only with an explicit `reset_state()`
   design and a proof that no state crosses session boundaries.

For each candidate, run a seed-33 screen, then a matched confirmation, then
seeds 34 and 35 before promotion. Never select a model using the sealed split.

## Reproducibility rule

Every serious run needs a retained checkpoint, resolved config, package
versions, GPU/driver, elapsed time, metric, and exact code revision. Record
the outcome in `experiments/ledger.csv` and add the corresponding
`experiments/configs/NB-XXX.md` record before starting the next branch.

