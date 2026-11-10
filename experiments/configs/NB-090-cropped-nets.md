# NB-090 — cropped training and crop-averaged inference for the BatchNorm nets

Status: CLOSED 2026-11-09. Gates A and B FAILED (primary c5_adabn30: LOSO -0.0236, 1/8 up; known +0.0106, 3/4 up). Nets only: LOSO -0.0113, known +0.0170. No NB-091.

## Why

NB-089 closed the external-data route (LOSO -0.020, known -0.038). The band-power
nets are trained on one fixed 4-s window per trial, so each net sees exactly one
view of every training window. Cropped training (Schirrmeister et al. 2017,
Braindecode "cropped decoding") is the standard way to get more out of small EEG
sets with shallow band-power nets: random sub-window crops act as temporal-shift
augmentation, and averaging several crops at test time is a cheap ensemble. It
also fits the leader's 2.4x evaluation time (1022 s vs our 429 s). The heads are
`LazyLinear` sized to 480 samples, so this needs retraining; it is not
inference-only.

## Method

- **Units.** The eight LOSO folds and the known configuration (P04/P10 sessions
  2/3 held out). Unlike NB-083, the known unit is retrained too (cropped nets
  cannot reuse the NB-079 checkpoints).
- **Nets.** The six BatchNorm families of hybrid H (sh, sha, shB, shBa, fb, fba),
  three seeds each, NB-065/067 hyper-parameters, 45 epochs, NB-083 seed formula,
  subject-balanced weights. Aligned families use the same causal alignment and
  prior (the unit's training mean covariance).
- **Training.** Every window in every batch is a random 3-s crop (360 of 480
  samples), a fresh offset each time.
- **Inference (primary, `c5_adabn30`).** Five crops per window at offsets 0, 30,
  60, 90, 120 samples. Each crop position runs through causal AdaBN (n0 = 30) as
  its own acquisition-ordered sequence; each crop is part of the current window,
  so this is causal and contract-legal. The five softmax outputs are averaged.
- **Sensitivity (reported, not promotable):** centre crop only (`c1_adabn30`);
  nine crops (`c9_adabn30`); five crops without AdaBN (`c5`).
- **Scoring.** Exactly as the NB-087 package runs: H = 0.40 covbal + 0.10 ms/msa
  + 0.50 nets, then prior equalisation (gamma 1, n0 30). covbal, ms, msa come
  from the saved NB-065 / NB-072 / NB-079 probabilities.
- **Reference.** The NB-087 configuration from the saved NB-083 nets (known unit:
  the NB-079 global checkpoints as re-scored in NB-083). Seed noise between
  retrainings is about 0.005 LOSO.

## Pre-declared gate (primary variant only, paired per unit)

PASS if either established gate holds:

- **A, unseen-subject:** LOSO mean >= reference + 0.02 with >= 5/8 folds up,
  and P04/P10 later sessions mean >= reference - 0.01;
- **B, session-shift:** LOSO mean >= reference - 0.01, and P04/P10 later
  sessions mean >= reference + 0.02 with >= 3/4 up.

Cropping can plausibly act on either half, so both established gates are
allowed; this is a two-way multiplicity, recorded here before running.

## Command (PowerShell, repo root)

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
.venv\Scripts\python.exe scripts/run_nb090_cropped_nets.py
```

Re-score only: add `--score-only`. Resumable: one checkpoint per net in
`outputs/NB-090/parts`, one npz per unit, written atomically. Expected about
1.5-2 h on the RTX 4060 Ti (162 nets, as NB-083 plus the known unit) and about
1.5-2 GB RAM. Outputs: `outputs/NB-090/results_nb090.csv` and the gate verdict
on stdout.

## If it passes — NB-091 final fit and package

Retrain the 18 cropped nets on all public PROTEUS data, change `submission.py`
from NB-087 only in the net forward (five crops, per-crop AdaBN state, average),
and verify as NB-087 (parity, batch == one-window, reset determinism,
official-stream replay). Measure inference time: the net part costs about 5x, and
the total must stay well under the 60-minute A100 budget. Submission per the
standing threshold.
