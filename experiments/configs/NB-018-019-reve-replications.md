# NB-018 / NB-019 — fixed REVE replications

## Question

Does the promising NB-017 REVE seed-33 screen replicate under the unchanged
official REVE recipe?

## Fixed design

- Task/dataset/split: public PROTEUS streamed task and the fixed
  subject-disjoint split used by NB-017.
- Model/preprocessing: identical NeuralBench `reve` overlay, including
  `brain-bzh/reve-base`, 200 Hz preprocessing, standard scaling, clamp 15,
  position handling, mean aggregation, and configured LoRA targets.
- Seeds: NB-018 = 34; NB-019 = 35.
- Checkpoint policy: retain `best.ckpt` and full-state `last.ckpt`; reruns
  resume automatically.
- Primary metric: `test/bal_acc_stream_mean`.

## Commands

```powershell
python scripts\run_nb018_reve.py --preflight
python scripts\run_nb018_reve.py

python scripts\run_nb019_reve.py --preflight
python scripts\run_nb019_reve.py
```

Run one at a time unless GPU memory is confirmed free: NB-017 peaked at about
10.6 GB. Do not alter REVE configuration, preprocessing, or training budget.

## Promotion rule

Compare the fixed seed-33/34/35 REVE mean and variance with the existing CTNet
series. Only if REVE is competitive across this series may we pre-register a
validation-selected CTNet+REVE fusion.

## Results

NB-018 (seed 34) scored `0.3906663656`; NB-019 (seed 35) scored
`0.3561911285`. With NB-017 seed 33 (`0.3686593771`), the fixed REVE series
mean is `0.3718389571` with sample SD `0.01746`. This exceeds CTNet's fixed
three-seed mean (`0.3547931015`) and promotes a same-preprocessing three-REVE
ensemble before attempting any cross-architecture fusion.
