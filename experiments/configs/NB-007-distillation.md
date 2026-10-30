# NB-007 — CTNet-to-EEGNet teacher–student distillation

## Decision

Adopt teacher–student distillation as the next research branch after the
matched CTNet seed series completes. Its purpose is to transfer a stronger
CTNet decision function to a compact EEGNet student while preserving the Track
2 causal, streamed inference contract.

It is **not** a training-speed optimization: teacher inference adds work during
training. The hypothesis is improved generalization and a smaller deployable
student, not lower wall-clock cost.

## Precondition

Met on 2026-10-29: NB-004--NB-006 establish CTNet's three-seed public result
(`0.35479 ± 0.00577`). Use the CTNet checkpoint(s) selected without reference
to the sealed competition score.

## Planned fixed protocol

- Teacher: best CTNet checkpoint for the matching seed; consider a frozen
  three-seed CTNet ensemble only after the single-teacher version is measured.
- Student: EEGNet, initialized and trained independently for the matching seed.
- Training data: the same public training partition used by NeuralBench.
- Teacher targets: frozen CTNet logits computed online for training windows
  only; no validation or test teacher outputs are consumed.
- Student loss: hard-label cross entropy plus temperature-scaled KL divergence
  from frozen teacher logits, with fixed pilot values `T=2.0` and KD weight
  `0.5`.
- Evaluation: unchanged `test/bal_acc_stream_mean`, one causal window at a
  time, with no test labels, test logits, or state transfer between sessions.
- Submission: student only; no teacher ensemble or teacher computation at
  inference time.

## Leakage safeguards

- Never train a teacher or tune distillation parameters on the sealed score.
- Never use held-out public test labels in teacher fitting, target generation,
  or hyperparameter selection.
- Cache only teacher outputs for the student's training rows; regenerate them
  whenever the teacher, split, or preprocessing changes.

## Promotion rule

Run a seed-33 pilot first. Promote it to seeds 34 and 35 only if the student
improves on the matched EEGNet result and remains competitive with CTNet. Make
the adoption decision from the paired three-seed comparison, not one score.

## Command

```powershell
python scripts\run_nb007_distillation.py
```

The launcher discovers NB-004's unique retained `best.ckpt`. If a cache clean
or additional checkpoint makes that ambiguous, pass its explicit path with
`--teacher-checkpoint`. After interruption, rerun with `--retry` to reuse the
full-state `last.ckpt`.

## Outcome

- Status: completed
- Student checkpoint: `C:\Users\alext\Documents\BCI\r\NB007\...\best.ckpt`
  (SHA-256 `E46E65AA689AC9530D70EF6F93D16488DBEC39A4CD452F4B641474815CB5008B`)
- Resume checkpoint: full-state `last.ckpt`, epoch 16 / step 384
- Teacher: NB-004 CTNet seed 33 (SHA-256
  `681DE0A9F995748D04A8244441C1255E67FD3EF6F0EAF728722BF92F372E5318`)
- `test/bal_acc_stream_mean`: `0.2987827659`
- Other metrics: pooled balanced accuracy `0.2990419567`, accuracy
  `0.2980132401`, macro F1 `0.2868880630`
- Record: `C:\Users\alext\Documents\BCI\results\NB-007\20261030T015446Z\result.json`

This is below matched ordinary EEGNet seed 33 (`0.2991852760`) and well below
CTNet seed 33 (`0.3490490913`). Do not replicate this fixed `T=2.0`, KD-weight
`0.5` configuration at seeds 34/35; retain it as a negative pilot. Follow-up
screens must cache frozen teacher logits before student training and isolate KD
weight and temperature from the no-KD control.
