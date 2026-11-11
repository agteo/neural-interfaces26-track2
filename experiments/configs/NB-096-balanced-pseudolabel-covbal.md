# NB-096 — class-balanced, later-starting pseudo-label adaptation of the covbal head

Status: CLOSED 2026-11-11. Gates FAILED: bal_W10_s60 LOSO +0.0087 (5/8), known -0.0036 (2/4). All variants LOSO +0.009 to +0.011; bal_W3_s60 +0.011 / +0.003 (only one positive on both).

## Why

NB-095 (causal pseudo-label refit of covbal) gained on unseen subjects late in each stream (second
halves 8/8; W10 second half +0.033) but failed the gate: W10 whole streams LOSO +0.013, known -0.012.
NB-096a (`scripts/run_nb096a_pseudolabel_harm_diagnostic.py`, on the saved NB-095 outputs):

- pseudo-label accuracy does not explain the harm (corr with gain +0.15; known labels were more
  accurate than LOSO, 0.855 vs 0.782);
- confident selection is class-skewed: in 3 of 14 streams the largest class is 0.56-0.66 of the
  kept windows (ideal 0.33); those average -0.021 vs +0.005 (corr -0.41). Cues are balanced by design;
- early refits hurt: LOSO gain by stream fifth -0.000, -0.029, -0.010, +0.021, +0.027;
- the known loss is a few windows (P04 s3 last fifth, P10 s3), about 1 SE.

## Method (changes from NB-095 only)

- Class-balanced selection: a window pseudo-labelled c (argmax of the unadapted NB-087 output) is kept
  if its confidence is at or above the running (1 - frac) quantile among windows pseudo-labelled c.
- Weights: total session weight W x subject weight x min(1, n_kept / RAMP), split equally across the
  three classes, then equally across each class's kept windows. A refit needs >= 3 kept per class.
- Later start: no refit before window START.
- Unchanged: refit every 10 windows with warm start; fusion and prior equalisation as NB-087; the head
  used at window t is fitted on windows < t only.

Primary (pre-declared): `bal_W10_s60` (balanced, W 10, frac 0.5, START 60, RAMP 100).
Sensitivity (not promotable): `bal_W3_s60`; `bal_W10_s0` (balancing only, START 0, RAMP 50);
`unbal_W10_s60` (later start only). NB-095 `W10_top50` is printed for comparison.

Smoke test (synthetic): W 0 reproduces NB-087 to 2e-16 (balanced and not); windows before START are
unchanged (2e-16); changing windows from t = 90 on leaves windows 0-89 bit-identical (causal); balanced
weights give each class an equal share of the total.

Caveat: both fixes were chosen after looking at the same 12 units (NB-096a), so a pass is weaker
evidence than NB-095's would have been; they follow from stated mechanisms, not a knob search.

## Pre-declared gate (paired per unit; pass if either holds)

- A: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
- B: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.

Reference: NB-087 configuration.

## Command (PowerShell, repo root)

```powershell
.venv\Scripts\python.exe scripts/run_nb096_balanced_pseudolabel_covbal.py
```

CPU only (4 threads, GPU hidden), about 1.5 GB RAM, estimated 15-40 min. Resumable (one npz per unit
in `outputs/NB-096`, atomic); `--score-only`; `--only S1`.

## If it passes

Package as described in the NB-095 config (ship source tangent features, about 64 MB, and refit inside
`predict()`); check the size limit and inference time first.
