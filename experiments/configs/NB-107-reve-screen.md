# NB-107 — pretrained REVE under the current protocol (staged screen)

Status: CLOSED 2026-11-15, FAILED at stage 1. ft alone 0.491 over S1/S4/known (< 0.55); member vs NB-103 -0.022 (1/6), known -0.043 (0/4). Frozen probes FAIL (probe_chan -0.0055 / +0.0034). Measured: 202 s per ft unit on the GPU.

## Why

The sealed score is 0.752, against about 0.82 for 5th place. The levers tried since NB-087 have been
worth about +0.01 each. Even with true labels, per-session adaptation adds at most +0.075 (NB-097b),
so the gap is in the representation, not in how we adapt it. REVE (`brain-bzh/reve-base`, 22 layers,
512 wide, pretrained on 92 EEG datasets) was our strongest neural family on the early NeuralBench
proxy (NB-018 0.391). That run used the NeuralBench recipe, and REVE has never been scored under the
current protocol. The checkpoint is in the local HF cache (NB-064). The Fable review ranks this
first: the most likely gain is 0 to +0.02, with perhaps a 20% chance of +0.03 or more.

Evidence against: REVE was below static log-covariance on the proxy split, and NB-099 found larger
nets weaker on 2,655 windows.

## Input

Following the organisers' `reve_probe.py`:
- linear interpolation of 480 samples at 120 Hz to 800 samples at 200 Hz;
- per-window, per-channel z-score, clamped at +-15;
- 41 channel positions from REVE's position bank, in cache order (the EDF header NB-089a matched to
  the cache). The script stops if any name is missing from the bank;
- patches of 200 samples with overlap 20, giving 4 patches per channel.

The runtime `meta` carries `ch_names`, so a package can use the same positions. The weights (277 MB)
can ship in the ZIP or come from the workers' staged HF cache.

## Arms (`scripts/run_nb107_reve_screen.py`)

| Arm | What | Role |
|---|---|---|
| `probe_mean` | frozen encoder; patch-mean, then channel-mean features (512); covbal head recipe | secondary |
| `probe_chan` | frozen encoder; patch-mean features per channel (41 x 512); covbal head recipe | secondary |
| `ft` | LP-FT fine-tune, one seed, stateless at inference | **PRIMARY** |

- **Covbal head recipe:** causal per-session re-centring (prior = training mean, weight 30),
  standardise, `LogisticRegression(C 1e-3)` with subject-balanced weights.
- **LP-FT:** braindecode's default head (flatten, LayerNorm, Linear). First 5 epochs on the head only
  (lr 1e-3, encoder frozen). Then 10 epochs on everything: AdamW at lr 3e-5 for the encoder and 3e-4
  for the head, weight decay 0.05, cosine decay, batch 32, bf16 autocast, gradient-norm clip 1.0,
  subject-balanced cross-entropy.

## Pre-declared

Reference: **NB-103** (submitted, sealed 0.752).

- **Member fusion** for every arm: `equalise(0.35 delay + 0.1 ms + 0.35 nets + 0.2 REVE)`, gamma 1,
  n0 30.
- **Stage 1**, on the screen units S1, S4 and known (P04 s2/s3, P10 s2/s3), 6 units in all:
  continue to the other six folds only if both hold:
  - `ft` alone has a mean of at least 0.55;
  - the paired mean of the `ft` member vs NB-103 is at least 0.
  
  Otherwise stop: NB-107 FAILS.
- **Stage 2**, on all units: the gate vs NB-103 on the `ft` member (paired; pass if either holds):
  - A: LOSO >= +0.02 with >= 5/8 up, and known >= -0.01.
  - B: LOSO >= -0.01, and known >= +0.02 with >= 3/4 up.
- The probe arms are secondary. A probe pass needs a confirmation re-fit at C 3e-4. A pass of either
  kind goes to the user as a packaging decision. A fine-tuned package would need an all-public fit
  and a timing check against the 60-minute limit.

## Cost

- **GPU:** RTX 4060 Ti, 16 GB. About 4-6 GB at batch 32 for `ft`; the probe pass is light. CPU RAM
  about 3 GB; `probe_chan` holds 2,655 x 20,992 float64 features twice, about 0.9 GB.
- **Probe:** one feature pass over 2,655 windows (a few minutes) is cached in
  `outputs/NB-107/reve_feat.npy` (0.1 GB). Each head then takes about a minute.
- **ft:** unknown until measured. A rough guess is 5-15 minutes per unit. The S1 run gives the real
  figure: per-epoch losses are printed.

## Commands

Check free RAM (at least 4 GB) and that nothing else is using the GPU.

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
# 0. frozen probe, all units (feature pass + 18 head fits); secondary arms
.venv\Scripts\python.exe scripts/run_nb107_reve_screen.py --arm probe
# 1. stage 1 fine-tune: timing unit first, then the other two screen units
.venv\Scripts\python.exe scripts/run_nb107_reve_screen.py --arm ft --only S1
.venv\Scripts\python.exe scripts/run_nb107_reve_screen.py --arm ft --only S4
.venv\Scripts\python.exe scripts/run_nb107_reve_screen.py --arm ft --only known
# 2. only if the STAGE 1 line says CONTINUE: the remaining folds, then the gate
.venv\Scripts\python.exe scripts/run_nb107_reve_screen.py --arm ft
```

Outputs: `outputs/NB-107/<arm>/<unit>.npz`, `outputs/NB-107/results_nb107.csv`,
`outputs/NB-107/ch_names.json`. `--score-only` rescores. The probe step does not depend on the
fine-tune steps, and the two can run in either order.
