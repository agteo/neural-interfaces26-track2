# NB-154 — REVE fine-tuning recipe sweep

Status: CLOSED 2026-11-21, FAILED at stage 1 (no recipe advanced). Run by Claude at the user's request (stage 1 took 22 min).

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

## Result (stage 1, 2026-11-21)

| Recipe | Alone (6 units) | Member vs NB-103 | Known member | Stage 1 |
|---|---|---|---|---|
| R0_frozen | 0.474 | -0.0041 (2/6) | -0.0116 | stop |
| R1_lora | 0.542 | -0.0051 (1/6) | -0.0143 | stop |
| R2_top4 | 0.451 | -0.0094 (2/6) | -0.0210 | stop |
| R3_llrd | 0.473 | -0.0042 (3/6) | -0.0157 | stop |
| R4_lora_cbn | **0.617** | -0.0043 (3/6) | -0.0080 | stop (alone bar met, member bar missed) |

Nets alone on the same units: 0.665. R4 is the best REVE result so far (NB-107 0.491, NB-108 0.526) and beats the
nets alone on S1 (0.761 vs 0.730; member +0.037), but P04 s2 / s3 stay weak (0.44 / 0.50) and S4 loses (-0.031).
The session elements (causal alignment + causal BN), not the fine-tuning method, carry the gain: R1 -> R4 +0.075.
Early stopping picked mid-run epochs (2-12), so the smaller head and augmentation removed NB-107's memorisation,
but no recipe makes REVE a positive fusion member. REVE route closed again; any follow-up (e.g. R4 with a larger
fusion weight or more seeds) would be post hoc.

## POST HOC stage 2: R4 on all 12 units, seeds 0 + 1 (2026-11-21, user asked to proceed)

R4 missed the stage-1 member bar, so this run is post hoc and a pass would need fresh-seed confirmation.

| | LOSO vs NB-103 (8) | known vs NB-103 (4) |
|---|---|---|
| member w 0.2 (pre-declared fusion) | **+0.0166** (SE 0.0092, 6/8) | -0.0039 (SE 0.0070, 2/4) |
| post hoc w 0.1 | +0.0056 (4/8) | +0.0038 (2/4) |
| post hoc w 0.3 | +0.0196 (6/8) | -0.0120 (1/4) |
| post hoc w 0.4 | +0.0135 (6/8) | -0.0320 (1/4) |

R4 alone 0.660 LOSO / 0.636 known (nets alone 0.664 overall). Gate A needs LOSO >= +0.02: FAIL by 0.003.
Largest LOSO member gain since NB-103, about 1.8 SE; known stays the weak side. Not a submission candidate as
it stands: no fresh-seed confirmation, no NB-148-configuration (shuffled-stream) score, no package or timing check.
