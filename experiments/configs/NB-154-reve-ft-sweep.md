# NB-154 — REVE fine-tuning recipe sweep

Status: QUEUED 2026-11-21 (waiting for RAM: track 1 NB-115V is using about 8 GB). Run by Claude at the user's request.

## Why

The 2026-11-21 Fable review ranks under-tested foundation-model fine-tuning as the most likely cause of the gap to
the ~0.84 leaders. Our two REVE fine-tunes were one recipe each and both scored below the frozen probe
(NB-107 LP-FT 0.491 alone, train loss 1e-4; NB-108 0.526; frozen channel probe 0.548). Fine-tuning hurt, which
points at over-fitting with ~2k windows and an 84k-dim flatten head, not at the model.

## Recipes (`scripts/run_nb154_reve_ft_sweep.py`)

Common: small per-channel head (mean over patches, LayerNorm, shared Linear 512 -> 32 + GELU, flatten 1,312,
dropout 0.5, Linear 3); augmentation (time shift +-0.25 s, noise 0.1 SD, channel dropout 0.1); inner validation
on one training subject (never P04 / P10) with best-epoch weights kept; AdamW wd 0.05, warm-up + cosine, bf16.

| Recipe | Trainable | Epochs | lr |
|---|---|---|---|
| R0_frozen | head only | 15 | 1e-3 |
| R1_lora | LoRA r8 on qkv / out, all 22 blocks + head | 12 | 1e-3 |
| R2_top4 | top 4 blocks + final norm + head | 10 | 3e-5 (head 1e-3) |
| R3_llrd | everything, layer-wise decay 0.8 | 8 | 5e-5 top (head 1e-3) |
| R4_lora_cbn | R1 + causal alignment, session-batch BN head, causal BN at inference | 12 | 1e-3 |

## Pre-declared

Reference NB-103 (chronological), member `equalise(0.35 delay + 0.1 ms + 0.35 nets + 0.2 REVE)`, as NB-107 / 108.

- Stage 1 (S1, S4, known; 1 seed): a recipe advances only if alone >= 0.58 and member vs NB-103 >= 0.
  None advances -> NB-154 FAILS, REVE route stays closed.
- Stage 2 (all 12 units, seeds 0 + 1; best 2 advancing recipes at most): gate A or B vs NB-103.
- A stage-2 pass leads to an NB-148-configuration rescore on shuffled streams plus a package / timing check
  (REVE is 69M parameters; sealed limit 3,600 s). Not built here.

## Cost

Stage 1 about 60-90 min GPU for all five recipes; stage 2 about 1.5-2 h per recipe. Queue script checks
free RAM >= 5 GB, GPU memory < 4 GB and no other python job > 2 GB before the smoke test and before each recipe.
Logs: `outputs/NB-154-smoke.log`, `outputs/NB-154-stage1.log`; results `outputs/NB-154/results_stage1.csv`.
