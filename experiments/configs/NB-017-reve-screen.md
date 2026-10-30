# NB-017 — REVE pretrained-representation screen, seed 33

## Question

Can NeuralBench's official pretrained REVE adaptation recipe provide a strong,
architecturally distinct Track 2 candidate relative to CTNet and NB-013?

## Design

- Task: `eeg _motor_imagery_stream` on public PROTEUS.
- Model: NeuralBench `reve` overlay: pretrained `brain-bzh/reve-base`, linear
  probe with the official LoRA target modules.
- Seed: 33.
- Preprocessing: the registered REVE recipe, deliberately different from
  CTNet: 200 Hz, 0.5--99.5 Hz bandpass, `StandardScaler`, clamp 15, and
  non-normalized electrode positions as required by the pretrained model.
- Checkpoints: retain selected `best.ckpt` and full-state `last.ckpt`; ordinary
  reruns resume safely.
- Primary metric: `test/bal_acc_stream_mean`.

## Commands

```powershell
python scripts\run_nb017_reve.py --preflight
python scripts\run_nb017_reve.py
```

The first REVE run may download `brain-bzh/reve-base`. Run preflight first;
it validates the resolved model/split/resume policy without loading data or
downloading pretrained weights.

## Promotion rule

This is an architecture-diversity screen, not an automatic replacement for
NB-013. Promote REVE only if its streamed score is competitive and its training
completes with fully recorded provenance. Then replicate at seeds 34/35 before
testing a validation-selected CTNet+REVE fusion.

## Result

Completed with `test/bal_acc_stream_mean = 0.3686593771`, narrowly above
NB-013 (`0.3669995368`). The retained checkpoint SHA-256 is
`C708F12A1C2A6813949E8E42F90DFBCBE40A29B3ABBC0703B103B124785A1896`.

This screen is promising but not a promotion: replicate the unchanged recipe
at seeds 34 and 35 before selecting REVE or constructing any fusion.
