# NB-108 — REVE rescue: aligned input + session-adaptive head

Status: CLOSED 2026-11-15, FAILED at stage 1. Alone 0.526 over S1/S4/known (< 0.58; plain BN 0.498); member vs NB-103 -0.0257 (0/6); known -0.0350 (0/4). P04 s2/s3 alone 0.40/0.43. POST HOC: designed after the NB-107 screen units were seen.

## Why

NB-107's fine-tuned REVE had no session adaptation and collapsed on P04's later sessions: 0.34 and
0.35 alone. It failed stage 1: alone 0.491; member vs NB-103 -0.022, known -0.043. The user asked
for one rescue attempt, with the design checked by Fable (2026-11-15). Fable's main points:
- What rescued our nets on known sessions was mainly causal AdaBN (NB-081 / NB-083, known +0.035 to
  +0.045), not alignment.
- The direct REVE analogue is a session-adaptive head: causal per-session standardisation of the
  pooled encoder features.
- Test-time LayerNorm adaptation amounts to TENT, which failed in NB-088.
- Keep the per-window z-score.
- 0.55 alone is too low a bar: the frozen probe reached 0.548 and still failed.
- Fable's estimates: about 15-20% to pass stage 1, about 5% to pass the full gate, about 3% for a sealed
  gain of +0.02 or more.

## Model (`scripts/run_nb108_reve_session_adaptive.py`)

1. **Alignment:** causal per-session Euclidean alignment (`run_nb070 causal_align`). The prior is the
   mean training-window covariance, with weight 30. Training and held-out streams are aligned the same
   causal way. The script checks causality.
2. **Input:** NB-107's REVE recipe: interpolate to 200 Hz, per-window per-channel z-score, clamp at
   +-15.
3. **Network:** REVE encoder -> mean over patches -> 41 x 512 flattened -> `BatchNorm1d` -> dropout 0.5
   -> `Linear(3)`.
4. **Training:** single-session batches of 32, so the BatchNorm sees one session's statistics per batch.
   Then 5 epochs on BN + head with the encoder frozen, then 3 epochs on everything: encoder lr 1e-5,
   head lr 3e-4, cosine, AdamW wd 0.05, bf16, subject-balanced. 2 seeds averaged.
5. **Inference:** the BatchNorm is causal per stream (run_nb099 `CausalBN`): the prior is the training
   running statistics with weight 30, updated with every window seen so far. Predictions with plain BN
   are saved too, for diagnosis.

## Pre-declared

Reference: **NB-103** (submitted, sealed 0.752). Member fusion as NB-107:
`equalise(0.35 delay + 0.1 ms + 0.35 nets + 0.2 reve)`.

- **Stage 1** (S1, S4, known; 6 units). Continue only if all three hold:
  - alone mean >= **0.58**;
  - member vs NB-103 >= 0;
  - known member >= -0.01.

  Otherwise NB-108 FAILS and the REVE route is closed, with no further variants.
- **Stage 2** (all units): gate A or B vs NB-103 on the member.
- **Confirmation** (only after a stage-2 pass): two fresh seeds (`--confirm`) on all units must pass the
  gate too before any packaging decision. A package would still need an all-public fit, two 277 MB
  encoders, and a timing check at batch size 1.

## Cost

GPU (4060 Ti). Expect roughly 4-6 min per unit: 2 seeds x (5 frozen-encoder epochs + 3 full epochs).
NB-107 measured 202 s for 15 epochs on one seed. Stage 1 takes about 15-20 min; all folds about 45 min
more. CPU RAM about 3 GB.

## Commands

Check free RAM (at least 4 GB) and that the GPU is idle.

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
# stage 1 (check the first lines: "device cuda", "REVE checkpoint: 139/139")
.venv\Scripts\python.exe scripts/run_nb108_reve_session_adaptive.py --only S1
.venv\Scripts\python.exe scripts/run_nb108_reve_session_adaptive.py --only S4
.venv\Scripts\python.exe scripts/run_nb108_reve_session_adaptive.py --only known
# stage 2, only if the STAGE 1 line says CONTINUE
.venv\Scripts\python.exe scripts/run_nb108_reve_session_adaptive.py
# confirmation, only if the stage-2 GATE line says PASS
.venv\Scripts\python.exe scripts/run_nb108_reve_session_adaptive.py --confirm
```

Outputs: `outputs/NB-108/main|confirm/<unit>.npz` and `outputs/NB-108/results_main.csv`.
`--score-only` rescores.
