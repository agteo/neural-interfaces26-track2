# Track 2 final retrospective (2026-11-21)

## Outcome

The final sealed score is **0.775** cell-mean balanced accuracy (BA 0.774, accuracy 0.774, 944 s on the A100). It came
from NB-156, the last track-2 submission. The organisers' sealed baselines were EEGNet 0.493 and SincShallowNet 0.588.
The leaders were around 0.846 and the top ten 0.834 to 0.859 on the 17 November board, so we finished well above the
baselines but outside the top group.

This document summarises the whole track 2 effort: 157 numbered experiments over 24 days (NB-000 on 2026-10-29 to
NB-156 on 2026-11-21). Per-experiment detail lives in `docs/00-experiment-results-index.md`,
`docs/05-experiment-learnings.md` and `experiments/ledger.csv`.

## Sealed score history

| Submission | What changed | Sealed | Gain |
|---|---|---|---|
| first package | early fusion | 0.64 | |
| NB-069 | band-power net ensemble + covariance fusion | 0.683 | +0.04 |
| NB-084 | hybrid fusion (aligned + unaligned nets) + causal AdaBN | 0.737 (0.734 after the 10 Nov rerun) | +0.05 |
| NB-105 | NB-087 class-prior equalisation + time-delay covariance branch (NB-103) | 0.752 | +0.018 |
| NB-116 | + per-run cue-balance (urn) prior | 0.753 | +0.001 |
| NB-110 | order-3 delay embedding, no urn | 0.753 | 0.000 |
| NB-148 | cold-start priors n0 10 for the shuffled sealed order | 0.756 | +0.003 |
| **NB-156** | **+ fine-tuned REVE member (0.2 of the fusion)** | **0.775** | **+0.019** |

Almost all the sealed gain came from four steps: diverse nets, session adaptation (alignment + AdaBN), the
time-delay covariance branch with prior equalisation, and the REVE member. The fifteen days between NB-105 and NB-156
added +0.004 in total until the last submission.

## The final model (NB-156)

One causal, streaming model. It is told nothing about the subject and resets per session.

- **Fusion:** `0.8 x [0.4 delay3 + 0.1 ms + 0.5 nets] + 0.2 REVE`. A causal class-prior equalisation (gamma 1,
  n0 30) is applied to the fused probabilities.
- **delay3:** time-delay covariance branch. For each band it takes the OAS covariance of the signal stacked with
  two lagged copies, takes the matrix log, re-centres causally per session on the source reference (prior n0 10), and
  applies a logistic-regression head.
- **nets:** band-power ShallowNet, WideShallow and FBNet ensembles, each trained on raw and on causally
  Euclidean-aligned input. **ms:** multiscale temporal nets (raw + aligned). All nets use causal AdaBN: BatchNorm
  statistics are blended with the running statistics of the current session (n0 10).
- **REVE:** the pretrained `brain-bzh/reve-base` model (69M parameters). It is fine-tuned with LoRA (rank 8, on the
  attention projections of all 22 blocks) and a small per-channel head. Its input is causally aligned per session,
  and its head uses causal per-session BatchNorm at inference. Training used single-session batches, augmentation
  (time shift, noise, channel dropout) and inner-validation early stopping. Two seeds are averaged.
- **Run:** 944 s sealed against the 3,600 s limit, and 9.4 MB.

## What worked

| Lever | Where it showed | Size |
|---|---|---|
| Filter-bank OAS log-covariance instead of end-to-end CNNs | early dev | +0.07 over normalised baselines |
| Causal per-session re-centring and Euclidean alignment | LOSO | +0.04 |
| Diverse net families (band-power nets, multiscale nets, aligned + unaligned) in a probability fusion | LOSO | 0.55 to 0.69 |
| Causal AdaBN | known later sessions | +0.04 (LOSO neutral) |
| Causal class-prior equalisation | known later sessions | +0.03 |
| Time-delay covariance branch replacing covbal | dev | +0.007 LOSO / +0.023 known |
| Cold-start priors for the shuffled sealed order | sealed | +0.003 |
| Fine-tuned REVE with session adaptation, as a fusion member | sealed | +0.019 |

The common thread is that session adaptation (re-centring, alignment, AdaBN, causal BN) is what makes every
representation transfer across sessions and subjects, including REVE.

## What did not work (closed)

- **Training-data changes:** external BNCI 2015-004 data, 3-s crops, extra windows per cue, rest as a fourth
  class, longer training and modern schedules (NB-089 to NB-091, NB-136, NB-146).
- **Gradient test-time adaptation and pseudo-labels:** TENT, pseudo-label covariance refits, class-mean EM and
  teacher-steered tracking (NB-088, NB-095 to NB-097, NB-142, NB-147). Label-free adaptation is capped by the
  model's own label quality.
- **More of the same:** more nets, stacking, new braindecode architectures (IFNet, ATCNet), SPD nets, order-4
  delays, finer filter banks (NB-094, NB-098, NB-099, NB-120, NB-130, NB-140).
- **Other signal content:** evoked waveforms, phase locking, spectral shape, complexity features
  (NB-101, NB-106, NB-125, NB-139).
- **Subject and interface tricks:** fingerprint dispatch, subject erasure, interface detection (NB-079,
  NB-122, NB-132, NB-133).
- **Decision-layer tweaks after NB-105:** urn, temperature, transition filters, kNN propagation, session clustering
  (NB-112 to NB-119, NB-145, NB-149 to NB-151). Each was within ±0.01 on dev and ±0.003 on sealed.

## Key learnings

1. **New information transfers; tuning does not.** Dev gains from tuning existing members reached the sealed board
   at about 1/6. The time-delay branch and REVE, which added a genuinely new view of the signal, transferred in
   full or better (REVE: dev +0.016 LOSO, sealed +0.019). Rank candidate directions by how much new information they
   bring, not by their dev delta.
2. **Don't close a direction on recipe failures.** REVE was declared "closed for good" after NB-107 and NB-108
   (15 November). NB-108 had already shown the fix working (session adaptation lifted REVE from 0.491 to 0.526).
   The recipe that worked (LoRA + causal alignment + causal session BN) was only tried on the final day, so about
   40 experiments went into low-transfer tweaks in between. Separate "this recipe failed" from "this model cannot
   help", and keep cheap follow-ups open when a direction is improving.
3. **A weak stand-alone model can be the best fusion member.** REVE alone scored 0.617 to 0.66 against the nets'
   0.665 to 0.69, yet it gave the largest fusion gain. What matters is complementarity, and stand-alone bars can
   filter out the most useful members.
4. **Use two gates: unseen subjects and known later sessions.** Session-shift fixes (AdaBN, equalisation) cannot
   show on LOSO by construction. Gate A (LOSO) and gate B (known later sessions of P04 and P10) caught each kind.
   P10 alone was an over-optimistic guard; P04 exposed real collapses.
5. **Verify the evaluation conditions, not just the rules text.** The sealed order stopped being chronological
   within sessions after the 10 November rerun (NB-141). Re-scoring on shuffled streams correctly predicted that
   the urn prior was neutral and that cold-start priors were worth +0.003.
6. **Package discipline paid off.** Every one of eight submissions loaded and ran. That was thanks to bit-identical
   parity checks against the offline code, one-window vs batch, deepcopy and `reset_state()` checks, a local
   replay through the organisers' streaming evaluator, and a test of the extracted ZIP.

## What we would do differently

- After the first sealed result showed small dev gains not transferring (NB-116, 19 November), switch the budget to
  new-information levers: pretrained EEG models with session adaptation, more REVE seeds, REVE weight and recipe
  tuning, and other foundation models.
- Track a "re-open" list of closed directions with the specific recipe that failed, and revisit it when new
  adaptation tools appear (causal session BN arrived in NB-108 but was not combined with a proper fine-tune until
  NB-154).
- Keep a running estimate of dev-to-sealed transfer by lever type and use it in place of raw dev deltas when
  choosing what to run.

## Pointers

- Final package: `submissions/NB-156-nb148-reve-r4.zip` (gitignored), config
  `experiments/configs/NB-156-nb148-reve-r4-package.md`, scripts `run_nb154_reve_ft_sweep.py`,
  `run_nb155_reve_r4_confirm.py`, `run_nb156_final_fit.py`, `verify_nb156_package.py`.
- Replay: `scripts/replay_official_stream.py` (needs `TRACK2_DATA_DIR`).
- Compliance: `docs/04-track2-compliance-checklist.md`.
