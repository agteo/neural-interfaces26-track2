# NB-103 — replace covbal by the NB-102 delay-covariance branch in the fusion

Status: PASSED 2026-11-13 (gate B, primary and confirmation). Swap LOSO +0.0066 (6/8), known +0.0225 (4/4); C 3e-4 re-fit +0.0066 (6/8) / +0.0238 (3/4). Packaging is the user decision.

## Why

NB-102's time-delay covariance branch beats covbal alone (LOSO 0.581 vs 0.551, 6/8 up; known 0.620 vs
0.565, 4/4) and is wrong less often where NB-087 is right (20% of those windows, against 28-33% for
NB-101). Added at weight 0.1 it gained only +0.005 / +0.009, and moving weight to it helped
(0.2 / 0.2: +0.008 / +0.020). The open question is whether it should *replace* covbal.

**Caveat:** this hypothesis was chosen after seeing the NB-102 units, and the fusion weights were
selected on the same units. A pass is weak evidence; hence the confirmation requirement below.

## Variants

| Variant | Fusion (then causal prior equalisation, gamma 1, n0 30, raw) | Role |
|---|---|---|
| NB-087 | `0.4 covbal + 0.1 ms + 0.5 nets` | reference |
| **`swap (primary)`** | `0.4 delay + 0.1 ms + 0.5 nets`, delay = NB-102 branch (C 1e-3) | **PRIMARY** |
| **`swap, C 3e-4 (confirmation)`** | the same, delay branch re-fitted at C = 3e-4 | **CONFIRMATION** |
| `NB-102 0.2cb+0.2delay` | `0.2 covbal + 0.2 delay + 0.1 ms + 0.5 nets` | sensitivity |

The weights are not tuned; 0.4 is covbal's weight in NB-087. Confirmation C = 3e-4 (pre-declared): the
delay features are 4x wider than covbal's (23,821 vs 6,027), so a smaller C is the natural robustness
check. Any other C would be tuning.

## Gate and decision rule (pre-declared)

Gate, paired per unit vs NB-087 (pass if either holds):

- A: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
- B: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.

**NB-103 passes only if both the primary and the confirmation meet the gate.** If the primary fails,
NB-103 fails and the re-fit is not run. A pass goes to the user for a decision, not to packaging.

## Packaging cost if it passes (for the decision, not built)

`submission.py` would compute the 82 x 82 delay covariance per band (7 matrix logs and a whitening per
window at 82 x 82 instead of 41 x 41), keep the causal per-session reference with `reset_state()`, and
carry a head of 23,821 x 3 weights. It must pass the checks in `scripts/verify_nb087_package.py` and the
official replay.

## Cost

- Part 1, score the primary: saved NB-102 outputs, CPU, seconds, < 1 GB RAM.
- Part 2, confirmation re-fit (only if the primary passes): the NB-102 fit at C 3e-4, about 1-1.5 h CPU,
  about 4.5 GB RAM (needs 6 GB free). Resumable, one npz per unit in `outputs/NB-103/delay_C3e-4/`.

## Commands

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
# 1. primary, from saved outputs (seconds)
.venv\Scripts\python.exe scripts/run_nb103_delay_swap.py
# 2. only if step 1 prints a primary PASS: confirmation re-fit, then the full decision
.venv\Scripts\python.exe scripts/run_nb103_delay_swap.py --refit
```

Output: `outputs/NB-103/results_nb103.csv`; stdout gives the per-unit tables, deltas / SE / units up,
the gate lines and the DECISION line.
