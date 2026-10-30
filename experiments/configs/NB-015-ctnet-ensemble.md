# NB-015 — four-member CTNet logit ensemble

## Question

Does the validated CTNet seed-36 member add useful diversity to the promoted
NB-013 three-member mean-logit ensemble?

## Fixed design

- Members: NB-004/005/006/014 CTNet checkpoints (seeds 33/34/35/36).
- Split and preprocessing: identical fixed public PROTEUS subject split.
- Inference: arithmetic mean of all four pre-softmax logits.
- Training: none; one-window streamed inference through NeuralBench's existing
  session-reset evaluation path.
- Primary metric: `test/bal_acc_stream_mean`.

## Commands

```powershell
python scripts\run_nb015_ctnet_ensemble.py --preflight
python scripts\run_nb015_ctnet_ensemble.py --smoke
python scripts\run_nb015_ctnet_ensemble.py
```

Run in that order. Preflight checks manifest-matched paths, hashes, and the
common split without loading data. Smoke loads all four members and passes one
streamed batch without calculating a score. The final command evaluates only;
it does not train any model.

## Promotion rule

Use the four-member ensemble only if it exceeds NB-013's `0.3669995368` under
the same public metric. Otherwise NB-013 remains the current submission
candidate.

## Result

Completed with `test/bal_acc_stream_mean = 0.3617044091`, below NB-013's
three-member result (`0.3669995368`). NB-013 remains the ensemble submission
candidate; close the unweighted add-a-seed expansion branch.
