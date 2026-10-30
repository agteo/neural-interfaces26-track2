# NB-020 — three-REVE mean-logit ensemble

## Question

Can the fixed REVE seed-33/34/35 models reduce their observed seed variance
and improve on the strongest single REVE and NB-013 CTNet ensemble?

## Fixed design

- Members: manifest-verified REVE checkpoints NB-017/018/019 (seeds 33/34/35).
- Model/preprocessing: every member uses the same registered REVE recipe;
  therefore the ensemble consumes one common 200 Hz, standardized input path.
- Inference: arithmetic mean of the three pre-softmax logits, then class argmax.
- Training: none; streamed session-reset evaluation only.
- Primary metric: `test/bal_acc_stream_mean`.

## Commands

```powershell
python scripts\run_nb020_reve_ensemble.py --preflight
python scripts\run_nb020_reve_ensemble.py --smoke
python scripts\run_nb020_reve_ensemble.py
```

Run in order. The final command evaluates only and does not train models.

## Promotion rule

Promote this family ensemble only if it exceeds both NB-018's single-model
result (`0.3906663656`) and NB-013's CTNet ensemble (`0.3669995368`). If it
does not, retain the best individual REVE and assess a separately engineered
cross-preprocessing fusion only after validation safeguards are specified.

## Initial run status

The first result is invalid, not evidence against REVE ensembling. NeuralBench
loaded the foundation backbone before it constructed REVE's downstream
probe/LoRA wrapper, leaving that trained head random. The corrected ensemble
loader restores the full saved Lightning module after wrapper construction.
Rerun only after the corrected validation-only NB-021 audit succeeds.

## Corrected result

The corrected full-module restoration run completed with
`test/bal_acc_stream_mean = 0.3855055571`. It is a valid improvement over the
CTNet ensemble NB-013 (`0.3669995368`) and the REVE seed-series mean
(`0.3718389571`), but it does not clear the strongest individual REVE result,
NB-018 (`0.3906663656`). Keep NB-018 as the current submission candidate.
The earlier `0.3333333433` run remains invalid and must not be compared.
