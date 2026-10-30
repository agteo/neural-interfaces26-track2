# NB-013 — direct CTNet logit ensemble, public split

## Question

Do the three retained, independently initialized CTNet checkpoints make
complementary errors on the fixed public PROTEUS split?

## Design

- Members: retained CTNet checkpoints NB-004 (seed 33), NB-005 (seed 34), and
  NB-006 (seed 35).
- Split: the fixed subject-disjoint public split. All three resolved configs
  use `valid_random_state: 33` and `test_random_state: 33`; model seeds change
  initialization/training order, not the held-out subjects.
- Inference: one streamed window at a time; arithmetic mean of the three
  pre-softmax logits, then the existing CTNet metric path selects the class.
- Training: none. No labels, state, or teacher are used at inference.
- Primary metric: `test/bal_acc_stream_mean`.

## Command

```powershell
python scripts\run_nb013_ctnet_ensemble.py --preflight
python scripts\run_nb013_ctnet_ensemble.py --smoke
python scripts\run_nb013_ctnet_ensemble.py
```

Run the preflight first. It performs no data loading, training, or evaluation;
it verifies the three retained checkpoint paths and SHA-256 digests and proves
that their resolved public split settings match. The smoke check then loads the
three members, forwards one streamed test batch, and verifies that the
ensemble can be deep-copied by NeuralBench's session-reset callback; it does
not train or calculate a score. Only run the third command after both report a
`*-passed` status.

## Promotion rule

Promote only if the public result exceeds the individual CTNet seed-series
mean (`0.35479`). A promotion warrants a dedicated Benchopt submission solver
that packages all three checkpoints and performs the same mean-logit vote.
Otherwise retain the best single CTNet (NB-005) as the submission candidate.

## Result

Completed on 2026-10-30 with `test/bal_acc_stream_mean = 0.3669995368`.
This is `+0.01221` over the individual CTNet seed-series mean (`0.3547931015`)
and is the current best public result. The ensemble used the recorded
NB-004/005/006 checkpoint SHA-256 digests and mean-logit aggregation.
