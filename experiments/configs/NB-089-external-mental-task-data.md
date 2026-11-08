# NB-089 — external same-task data for the band-power nets (plan)

Status: planned 2026-11-08; nothing run. Phase 0 needs the user.

## Why this, why now

The band-power ensemble is saturated at 0.67--0.69 LOSO (NB-077), and every
label-free test-time mechanism beyond statistics and a class bias has failed
(NB-078, NB-082, NB-088). AdaBN and prior equalisation (NB-087, held) help the
known half. The unseen half is still limited by training on only eight
subjects. More subjects doing the same tasks is the one lever left with a
plausible +0.05, and it is the most likely reading of the leader's 2.4x
evaluation time (1022 s vs our 429 s): a model built on more data or a heavier
pretrained backbone. The deadline is 2026-11-21 and two submissions remain, so
this has to start now.

## Source data

PROTEUS cues three tasks: `mi` (kinesthetic motor imagery of the non-dominant
hand), `sub` (mental subtraction) and `word` (word generation from a letter).
Class indices follow the OpenViBE codes 33024 / 33025 / 33026, so 0 = mi,
1 = sub, 2 = word (consistent with NB-080 / NB-085: P04 loses class 1, the
subtraction class). Phase A re-checks this mapping.

| Source | Tasks that map | Subjects | Channels / rate | Licence | Role |
|---|---|---|---|---|---|
| BNCI 2015-004, Scherer et al. 2015 (MOABB `BNCI2015_004`; NeuralFetch `Scherer2015Individually`; NEMAR nm000144) | word association, mental subtraction, right-hand MI (navigation and feet dropped) | 9, two sessions on different days, 40 trials per class per day | 30, 256 Hz | CC-BY-NC-ND-4.0 | **primary**: the only open set with all three PROTEUS tasks, and it is cross-session |
| Dreyer 2023 (MOABB `Dreyer2023`) | left-hand MI only (non-dominant for most) | 87 | 27, 512 Hz | CC-BY-4.0 | sensitivity: partial labels, same lab and OpenViBE / Graz protocol |
| Shin 2017 B (MOABB `Shin2017B`) | mental arithmetic only (vs rest) | 29 | 30 EEG | to check | sensitivity: partial labels |

Known issues, recorded before running:

- **Labels.** NeuralFetch names the BNCI 2015-004 codes `math, letter,
  rotation, count, baseline`; the paper and the BNCI description name them word
  association, mental subtraction, spatial navigation, right-hand MI, feet MI.
  Phase A must confirm the code-to-task map against the BNCI description PDF
  before any window is labelled.
- **Population.** The paper describes nine end-users with central nervous
  system damage (stroke, spinal cord injury); NeuralFetch says healthy. Treat
  it as a domain shift either way.
- **Laterality.** BNCI MI is right hand; PROTEUS MI is the non-dominant hand
  (left for most). Primary uses it unchanged; mirroring left and right
  channels is a sensitivity.
- **Montage and reference.** 30 vs 41 channels, different reference. Causal
  alignment (already in half of the nets) re-centres spatial covariance per
  session, which should absorb much of this.

## Phase 0 — user checks (blocking, about 10 minutes)

1. Confirm on the Codabench Track 2 page that external data / pretraining is
   allowed and what disclosure is required. The 2026 public pages do not state
   it; the 2025 challenge allowed any dataset for pretraining. If it is not
   allowed, NB-089 stops here.
2. Confirm CC-BY-NC-ND use for model training is acceptable to you (no data is
   redistributed; only trained weights are submitted).
3. Install MOABB in the repo venv (the NeuralFetch study class requires
   `moabb>=1.7.1`):

```powershell
.venv\Scripts\python.exe -m pip install "moabb>=1.7.1"
```

## Phase A — NB-089a data build (CPU, no training, about 30--60 min incl. download)

Script to write: `scripts/run_nb089a_build_external_cache.py` (resumable per
subject, atomic writes).

1. Load BNCI 2015-004 through MOABB / NeuralFetch.
2. Replicate the PROTEUS chain exactly: notch 50 and 60 Hz, band-pass
   0.1--75 Hz at the recorded rate, resample to 120 Hz, microvolts, no scaling.
3. One 4-s window per cue starting 1 s after cue onset (PROTEUS rule; BNCI cue
   at 3 s, imagery to 10 s). A second window per trial is a sensitivity only.
4. Map onto the 41 PROTEUS channel positions with MNE spherical-spline
   interpolation (missing channels marked bad and interpolated); report how
   many of the 41 are measured vs interpolated.
5. Keep only word, subtraction and hand MI, relabelled to PROTEUS indices.
   Each subject x session is its own stream; context = 0.
6. Save `outputs/NB-089/external_bnci2015004.npz` (float32; x, y, subject,
   session, stream, onset). Expected size about 9 x 2 x 120 windows, under
   200 MB.
7. Feasibility check (pre-declared): within-dataset leave-one-subject-out
   3-class accuracy of the existing balanced causal covariance pipeline on the
   external cache. If it is below 0.40 (chance 0.33), the data carries too
   little task signal after mapping and Phase B is not run.

## Phase B — NB-089 screen (GPU, about 2--2.5 h, user runs)

Script to write: `scripts/run_nb089_external_joint_training.py`, structured
like NB-083 (resumable per fold, atomic npz per unit).

- **Units.** The eight LOSO folds and the known configuration (P04/P10
  sessions 2/3 held out, as NB-079/083).
- **Nets.** The six BatchNorm families of hybrid H (sh, sha, shB, shBa, fb,
  fba), three seeds each, same hyper-parameters and 45 epochs. Aligned
  families use the same causal alignment, computed per external session.
- **Primary (pre-declared): joint training.** External windows are added to
  each fold's training set; each external subject is one more group in the
  subject-balanced weights (`group_weights`), so a BNCI subject weighs the same
  as a PROTEUS subject.
- **Scoring.** Each variant is scored exactly as the NB-087 package would run
  it: H with causal AdaBN (n0 = 30) plus prior equalisation (gamma 1, n0 = 30),
  with covbal, ms and msa unchanged from the saved NB-065 / NB-072 / NB-079
  probabilities.
- **Reference.** The NB-087 configuration from the saved NB-083 nets. Seed
  noise between retrainings is about 0.005 LOSO; the gate is set above it.
- **Sensitivity (reported, not promotable from this run):** external weight
  per subject 0.5 and 2; pretrain on external then fine-tune on PROTEUS;
  left-right channel mirroring of the MI class; Dreyer 2023 left-hand MI and
  Shin 2017 B arithmetic added as partial-label sources.

## Pre-declared gate (for an unseen-subject lever)

Promote to the final fit if both hold, paired per unit against the reference:

1. LOSO mean at least 0.02 above, with at least 5 of 8 folds up;
2. P04/P10 later sessions mean not more than 0.01 below.

This mirrors the session-shift gate: this lever targets new participants, so
LOSO must move and the known half must not break.

## Phase C — NB-090 final fit and package (only if the gate passes)

Retrain the 18 BatchNorm nets on all public PROTEUS data plus the external
cache with the promoted recipe; keep covbal, ms and msa from NB-074. Only
`weights.pt` changes; `submission.py` is NB-087's, so inference time stays
about 430 s. Verify with a `verify_nb090_package.py` (as NB-087) and the
official-stream replay. Record the external-data disclosure in the package doc.

## Submission rule

Per the standing threshold, a submission is proposed only if NB-090's
development gain over NB-084 is well beyond a few points (LOSO about +0.03 or
more on top of NB-087's known-half gain), or near the deadline with the best
package available. The last slot is kept for the end.

## Timeline

| Date | Step |
|---|---|
| 2026-11-08/09 | Phase 0 (user); write Phase A script |
| 2026-11-09 | Phase A run and feasibility check |
| 2026-11-09/10 | Phase B script and run |
| 2026-11-11/12 | Phase C final fit, package, verify (if passed) |
| 2026-11-13 onward | submission decision; crop ensembling as a cheap add-on |

## Sources

- BNCI 2015-004 description: https://lampx.tugraz.at/~bci/database/004-2015/description.pdf
- NEMAR nm000144: https://nemar-website.pages.dev/dataset/nm000144
- Scherer et al. 2015, PLoS ONE, doi:10.1371/journal.pone.0123727
