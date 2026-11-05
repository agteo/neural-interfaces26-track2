# NB-041 — OOF failure-mode audit

Status: **completed (2026-11-05)**.

Result: 87/1900 q99 outlier windows scored 0.3448 accuracy versus 0.5196 for
non-outliers. The first 20 windows scored 0.4550 with a 17.5% outlier rate;
windows 50+ scored 0.5143 with a 2.4% rate. Subject 9 class-0 recall was
0.0670. This motivated NB-042 and NB-043.

## Purpose

NB-040's robust-update primary failed its adoption rule. Before designing a new
model, identify whether the base model's residual failures concentrate in early
session adaptation, a command class, or covariance outliers. This is a
diagnostic report, not a model-selection experiment.

## Fixed inputs and boundaries

- OOF predictions: `tracks/bci_decoding/outputs/NB-040/oof_base.csv`.
- Covariance cache: `tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz`.
- Reference: the unchanged NB-036/037 base (`n0=30`, all seven bands).
- Scope: train-plus-validation development windows only.
- The script must not fit a classifier, make a submission package, or read any
  `test_*` cache field. It must not alter NB-037 or choose a subsequent model.

## Pre-declared analyses

1. **Class failure:** recall, predicted frequency, and mean winning probability
   for each of the three classes, globally and by held-out subject.
2. **Session position:** report accuracy, cell-mean balanced accuracy, class
   recall, and confidence in bins `0–19`, `20–49`, and `50+`. Bins are fixed
   before inspection; results describe warm-up rather than select a parameter.
3. **Reference movement:** replay the base causal reference for each OOF
   held-out subject, using its fold's source-only training reference. Report
   each window's mean band innovation, mean reference step, and maximum
   innovation-to-source-q99 ratio.
4. **Outlier association:** split windows into `max_ratio_q99 <= 1` and `> 1`.
   Compare error rate and confidence. Also report per-stream count, accuracy,
   cell-mean balanced accuracy, outlier rate, and reference movement.
5. **Chronology readiness:** export stream, run, onset, and acquisition order.
   Do not infer BIDS session IDs from stream IDs. A later P04/P10 chronological
   evaluation requires a separately validated stream-to-session map and remains
   diagnostic only.

## Outputs

All files are written under `tracks/bci_decoding/outputs/NB-041/`:

- `window_diagnostics.csv` — one row per OOF window, joined to prediction,
  confidence, position, and causal-reference diagnostics;
- `class_summary.csv`, `position_summary.csv`, `stream_summary.csv`, and
  `outlier_summary.csv`;
- `report.md` — concise fixed-format interpretation with no recommendation to
  adopt a model.

## Interpretation rules

- A consistent early-bin deficit with low outlier association is evidence for a
  better initial reference/prior, not for changing `n0` again.
- A material error increase among `max_ratio_q99 > 1` windows supports a new,
  independently pre-registered robust or artifact-aware representation.
- A class-specific deficit supports a representation or head hypothesis only if
  it persists across most held-out subjects; it does not justify a logit-prior
  correction by itself.
- If none dominates, choose the next model family independently from this audit;
  a compact learned SPD representation is the higher-capacity candidate.

## Command

```powershell
.venv\Scripts\python.exe scripts\run_nb041_oof_failure_mode_audit.py
```
