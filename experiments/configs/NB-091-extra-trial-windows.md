# NB-091 — four training windows per trial from the unused cue time

Status: CLOSED 2026-11-10. Gates FAILED: LOSO -0.0305 (2/8), known -0.0068 (2/4); nets only LOSO -0.0513 (0/8), known +0.0075. No NB-092 final fit.

## Finding

Every cue in every public command run lasts 8.0 s: 84 runs (Acquisition and OnlineRaw, Graz and
BrainHero), 2655 cues, minimum and maximum duration 8.0 s, `end_trial` at cue + 8 s, feedback from
cue + 3 s. The competition window is cue + 1 s to cue + 5 s, so the last 3 s of every trial has never
been used for training. The learning curve (NB-039a) and training accuracy near 1.0 say the nets are
data-starved. Offset windows are correlated with the competition window, but they are real recorded
signal, not augmentation. NB-090 (shorter random crops inside the competition window) is different:
it changed the input length and added no new signal.

## NB-091a — extra window cache (CPU, about 10-20 min)

`scripts/run_nb091a_build_extra_windows.py`: the exact competition chain (NB-089a `chain`, fidelity
1.0000) on every command-run EDF; per cue the competition window (offset 1 s) and extras at offsets
2, 3, 4 s (the last ends at cue + 8 s). The offset-1 window must match a cached window with correlation
>= 0.999 and the same label, and every cached window must be matched exactly once, or the script stops.
Smoke test on sub-P04 ses-2 OnlineRawBH run 3: 30/30 cues matched, min correlation 1.00000, all to
stream 4, all extras valid.

## NB-091 — screen (GPU, about 2-3 h)

- Units, nets, hyper-parameters, seed formula and subject-balanced weights as NB-083 / NB-090.
- Training set = training windows plus their extras (about 4x). Held-out = competition windows only.
- Epochs 15 (pre-declared): 4x data x 15 = 60 original-epoch equivalents of gradient steps (45 in
  NB-083); keeps the run under about 3 h.
- Aligned families: each extra is whitened with the same causal reference as its trial's
  competition window (reference built from competition windows only, as at test time). Verified
  identical to NB-070 `causal_align` on the competition windows.
- Scoring exactly as NB-087 runs (AdaBN n0 30 + prior equalisation) against the NB-087 configuration.

## Pre-declared gate (paired per unit; pass if either holds)

- A, unseen-subject: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
- B, session-shift: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.

## Commands (PowerShell, repo root)

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
.venv\Scripts\python.exe scripts/run_nb091a_build_extra_windows.py
.venv\Scripts\python.exe scripts/run_nb091_extra_window_nets.py
```

Re-score only: add `--score-only`. Memory: NB-091a about 1 GB; NB-091 peaks about 3 GB (extras raw and
aligned, about 0.6 GB each, plus the training copy). Free RAM first.

## If it passes

NB-092: final fit of the 18 nets on all public windows plus extras; `submission.py` is NB-087's
unchanged (inference still sees one competition window), so only `weights.pt` changes and inference
time stays about 430 s. Sensitivities worth a later look: covbal and the multiscale nets on extras
too; offsets {2, 3} only.
