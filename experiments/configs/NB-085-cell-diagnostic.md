# NB-085 — per-cell diagnostic of hybrid H + causal AdaBN (the NB-084 configuration)

Status: completed (analysis only). Outcome: subject-specific class collapse; oracle bias bound +0.049 LOSO / +0.076 known; NB-086 opened.

## Motivation

NB-084 scored 0.737 on the sealed leaderboard against a leader of 0.838. The
band-power ensemble is saturated near 0.67--0.69 LOSO, so the remaining gap
must be located before the next mechanism is chosen. The sealed metric is
balanced accuracy per subject x session x context cell, averaged over cells,
so a collapsed class in one weak cell costs as much as a whole good session.
NB-080 saw subtraction recall of 0.34 / 0.14 on P04 sessions 2 / 3. This
diagnostic asks: is the loss concentrated in a class, a context (Graz vs
BrainHero), a branch, or a drift along the session?

## Inputs (all saved; nothing is retrained)

- NB-083 fold probabilities (`probs_subject_*.npz`, AdaBN n0 = 30 members)
  and known-session probabilities (`probs_known.npz`).
- covbal, ms from NB-065; msa from NB-072 (LOSO); covbal, ms, msa from NB-079
  (known configuration).
- Window metadata (run, context, onset) from the covariance cache
  `outputs/NB-036/oas_cov_run.npz`, re-ordered exactly as `load_joined` /
  `load_all` order the windows (asserted against the saved y and stream).

## Reported, per stream x context cell

- Balanced accuracy of H_adabn30 and of each branch (covbal, ms, nets).
- Per-class recall, true and predicted class frequencies, mean probabilities.
- Oracle constant log-probability bias bound: the best balanced accuracy any
  per-cell additive bias could reach (grid 0.1 over [-2, 2]^2). This is an
  upper bound for any prior / bias correction (NB-086), not a method.
- Per-run accuracy within each cell (drift along the session).

Context ids are the kit's first-seen integers (0 = interface of run 1).

## Decision rule (declared before running)

- If the mean oracle bias gain over cells is below 0.02, a label-free prior
  correction (NB-086) cannot pay and is not run.
- If one class recall is far below the others in the weak cells and the
  oracle gain there exceeds 0.05, NB-086 tests causal class-prior
  equalisation on top of AdaBN under the combined gate.
- If one context is systematically weaker across LOSO and known, the next
  representation work targets that context.

## Command

```powershell
python scripts/run_nb085_cell_diagnostic.py
```

Outputs: `tracks/bci_decoding/outputs/NB-085/cells_nb085.csv`, `runs_nb085.csv`.
