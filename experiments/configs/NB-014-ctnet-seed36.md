# NB-014 — CTNet seed-36 ensemble member

## Question

Does one additional independently initialized CTNet preserve the stable
single-model public performance needed to become a fourth ensemble member?

## Fixed design

- Task and public PROTEUS subject-disjoint split: unchanged from NB-004--006.
- Model: CTNet.
- Seed: 36, created from NeuralBench's seed-33 CTNet template because the
  shipped comparison grid exposes only seeds 33--35; both `seed` and
  `data.seed` are explicitly set to 36.
- Training: unchanged NeuralBench CTNet configuration, CUDA, and
  `data.num_workers=0`.
- Checkpoints: selected `best.ckpt` retained; full-state `last.ckpt` retained
  after validation epochs and resumed automatically after interruption.
- Primary metric: `test/bal_acc_stream_mean`.

## Commands

```powershell
python scripts\run_nb014_ctnet.py --preflight
python scripts\run_nb014_ctnet.py
python scripts\run_nb014_ctnet.py --collect
```

The preflight resolves the model, seed, public split, and resume policy without
loading data or training. Run the training command only after it reports
`"status": "preflight-passed"`.

Use `--collect` after a run (or after an interruption) to read the cached
result and write it to the new run record without submitting, resuming, or
starting any training work.

## Promotion rule

If NB-014 is within the established CTNet performance band and retains a valid
checkpoint, evaluate a separate predeclared four-member mean-logit ensemble.
Do not alter training hyperparameters or select by the sealed split.

## Result

Completed with `test/bal_acc_stream_mean = 0.3549309969`; retained best
checkpoint SHA-256 is `C7111873EA87B47D280AF3369F507100FB56AD95729889D7120D51373AD5CF35`.
The individual run is valid, but its addition was assessed only through NB-015.
