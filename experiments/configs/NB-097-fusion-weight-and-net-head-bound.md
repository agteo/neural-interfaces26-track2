# NB-097 — adaptive fusion weight (a) and net-head adaptation upper bound (b)

Status: NB-097a done 2026-11-11, negative: every covbal weight above 0.4 hurts, adapted or not (0.5: LOSO -0.007; ramp to 0.6: -0.019; 0.6: -0.029). NB-097b calibrated on S1: only lam 1 keeps the W0 control within 0.005 (drift 0.000; true_W3 nets-only +0.030); chosen --lam 1 --steps 50. Full run: nets true_W3 fused LOSO +0.020 (8/8), but pseudo_W3 -0.0025 LOSO / -0.0024 known, so the decision rule excludes net-head adaptation from NB-098. Joint true-label bound +0.075 (8/8). covbal pseudo_W3 with the NB-093 nets only +0.003 (3/8). Analysis only: they decide what goes into the
pre-declared NB-098 stack; neither is promotable on its own.

## Why

NB-095/096: causal pseudo-label adaptation of covbal is real but plateaus at about +0.01 LOSO in the
fusion, although adapted covbal alone gains about +0.05. Two reasons are testable cheaply:
covbal has a fixed 0.40 weight against 0.50 unadapted nets; and the nets themselves only get AdaBN.

## NB-097a — adaptive fusion weight (`scripts/run_nb097a_adaptive_fusion_weight.py`)

- Covbal weight a(t) = a0 + (a1 - a0) min(1, t / 100) at stream position t; ms/msa and nets share the
  rest in NB-087's 1 : 5 ratio; prior equalisation as NB-087. Causal (depends on t only).
- Covbal inputs: NB-096 adapted `bal_W3_s60` and `bal_W10_s60`, and the unadapted covbal (control).
- Schedules: fixed 0.4 / 0.5 / 0.6; ramps 0.4 -> 0.6 and 0.4 -> 0.7.
- Checks: a = 0.4 with unadapted covbal reproduces NB-087 (asserted).
- CPU, seconds, about 0.5 GB RAM. Output `outputs/NB-097a/results_nb097a.csv`.

## NB-097b — net final-layer adaptation bound (`scripts/run_nb097b_net_head_adaptation_bound.py`)

- For each of the 18 NB-093 nets per unit (saved checkpoints): final-layer inputs under causal AdaBN
  (n0 30, per stream; training streams too). Fine-tune only the final linear layer from its trained
  weights on source windows plus each held stream's first half; score the second half, as NB-095b.
- Procedure v1 (AdamW lr 3e-3, family weight decay, 300 steps) FAILED its own control on the S1 smoke
  test: W0 (source only) -0.046 nets-only, -0.040 fused; true_W3 +0.080 / +0.044; pseudo_W3 -0.014 vs
  base but +0.032 vs W0. Kept as `outputs/NB-097b/S1_v1_weightdecay_failed_control.npz`.
- Procedure v2: Adam lr 3e-3 with an L2-SP anchor to the trained weights. `--calibrate` (S1 only)
  tries lam in {0, 1e-3, 1e-2, 1e-1, 1} x steps {50, 300} and picks, among settings with
  |W0 drift| <= 0.005, the largest true_W3 gain. Pseudo-labels play no part in the choice. If no
  setting keeps the control within 0.005, NB-097b stops: the head cannot be fine-tuned safely.
- Variants: `W0` (source only, control for the procedure), `true_W3`, `true_W10` (true labels, upper
  bound), `pseudo_W3` (top-50% confident per class of the unadapted NB-087 output). The first half is
  weighted as W training subjects, equal per class.
- Joint bounds: fusion with both covbal (NB-095b `p_true_W3` / `p_pseudo_W3`) and nets adapted.
- Checks: features through the unchanged head reproduce the saved NB-093 AdaBN-30 probabilities
  (asserted per net). Reference: the NB-087 configuration with the NB-093 nets (the nets adapted here).
- GPU if available (small), else CPU. Peak RAM about 1-1.5 GB (raw and aligned windows). Resumable:
  one npz per unit in `outputs/NB-097b`; `--score-only`; `--only S1`.

## Decision rule (pre-declared)

- NB-098 includes a non-constant fusion schedule only if it beats `bal_W3_s60 a0.4` on LOSO with
  known not lower, and the unadapted-covbal control does not show the same gain.
- NB-098 includes net-head adaptation only if `true_W3` (nets, in fusion) adds >= +0.02 LOSO second
  half over NB-087 and `pseudo_W3` is positive on both halves with `W0` within +-0.005 of base.

## Commands (PowerShell, repo root)

```powershell
.venv\Scripts\python.exe scripts/run_nb097a_adaptive_fusion_weight.py
.venv\Scripts\python.exe scripts/run_nb097b_net_head_adaptation_bound.py --calibrate          # S1, picks lam/steps
.venv\Scripts\python.exe scripts/run_nb097b_net_head_adaptation_bound.py --lam <lam> --steps <steps>
```
