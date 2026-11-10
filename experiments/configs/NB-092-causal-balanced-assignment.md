# NB-092 — causal balanced assignment (Sinkhorn fixed point) on the fused probabilities

Status: CLOSED 2026-11-10. FAILED (LOSO -0.0044, 3/8; known +0.0042, 3/4). Flaw: the uniform pseudo-windows cancel from the fixed-point constraint, so n0 does nothing. Decisive: even non-causal whole-stream balancing reaches only LOSO -0.0033 / known +0.0132, so label-free balancing is exhausted.

## Why

Three training-data changes in a row hurt LOSO (NB-089 external, NB-090 crops, NB-091 extra trial
windows). Both promoted gains came from the decision layer at test time: AdaBN (NB-083) and prior
equalisation (NB-086). The NB-085 oracle per-cell bias leaves +0.035 LOSO / +0.045 known beyond NB-086,
and NB-086's grid improved monotonically with stronger correction (closed-loop gamma 1.5: known +0.043
vs +0.031 primary). NB-086 is a single step towards uniform predicted class frequencies; cues are
balanced by design (exactly 10/10/10 per 30-window run in the public data).

## Method (inference-only, CPU, minutes)

At each window t of a stream: solve for the 3-vector bias b such that the mean of
softmax(log p + b) over the current and earlier windows, plus n0 uniform pseudo-windows, is uniform
(fixed-point iteration with step rescaled by (n0+t)/t, warm-started from the previous window's b); predict
argmax(log p_t + b). State is one 3-vector plus the stream's past log-probabilities (at most about
200 x 3), reset per stream. Label-free and causal.

Checks before running: one unscaled step from b = 0 equals NB-086 exactly (2e-16); warm and cold
starts agree to 2e-7; worst marginal error 3e-4 over 2000 synthetic windows.

- Input: H with AdaBN n0 30 from the saved NB-083 / NB-065 / NB-072 / NB-079 probabilities (as NB-086).
- Reference: the NB-087 configuration (NB-086 raw, gamma 1, n0 30).
- Primary (pre-declared): `sinkhorn_n30`. Sensitivity: n0 10, 100.
- Diagnostics (not deployable): Sinkhorn over the whole stream (uses the future; the label-free upper
  bound for balancing) and the oracle per-cell bias (uses labels).

## Gate (paired per unit; pass if either holds)

- A: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
- B: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.

## Command

```powershell
.venv\Scripts\python.exe scripts/run_nb092_causal_balanced_assignment.py
```

Output: `outputs/NB-092/results_nb092.csv` and the gate on stdout. If it passes, NB-093 swaps
`_equalise` in NB-087's `submission.py` for the fixed point (weights unchanged), verified as NB-087.
