# NB-089 — external same-task data for the band-power nets (plan)

Status: CLOSED 2026-11-08. Phase A passed (fidelity 1.0000, feasibility 0.4656). Phase B gate FAILED: LOSO -0.0200 (3/8), known -0.0379 (0/4); nets only LOSO -0.0360, known -0.0736. External data hurts; no Phase C.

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

- **Labels (resolved 2026-11-08).** The authors' data-set description PDF
  states: 1 = WORD, 2 = SUB, 3 = NAV, 4 = HAND (right), 5 = FEET. MOABB 1.7.2
  and NeuralFetch name the same codes `math, letter, rotation, count,
  baseline`, which is wrong (MOABB calls code 1 `math`, but code 1 is word
  association). Phase A must map by numeric code, never by MOABB name:
  1 -> PROTEUS 2 (word), 2 -> PROTEUS 1 (sub), 4 -> PROTEUS 0 (mi); drop 3, 5.
- **Channels (from the PDF).** BNCI has AFz, F7, F3, Fz, F4, F8, FC3, FCz,
  FC4, T3, C3, Cz, C4, T4, CP3, CPz, CP4, P7, P5, P3, P1, Pz, P2, P4, P6, P8,
  PO3, PO4, O1, O2. Only 19 of the 41 PROTEUS channels are measured (F3, Fz,
  F4, FC3, FCz, FC4, C3, Cz, C4, CP3, CPz, CP4, P5, P3, P1, Pz, P2, P4, P6);
  22 would be interpolated, including C1/C2, CP1/CP2 and FC1/FC2 over the
  motor strip. This is the largest technical risk; the Phase A feasibility
  check must be run on the mapped 41-channel data, not the native 30.
- **Reference.** BNCI reference is the left mastoid, the same as PROTEUS (M1).
  Hardware filter 0.5--100 Hz with 50 Hz notch, 256 Hz.
- **Population.** The paper describes nine end-users with central nervous
  system damage (stroke, spinal cord injury); NeuralFetch says healthy. Treat
  it as a domain shift either way.
- **Laterality.** BNCI MI is right hand; PROTEUS MI is the non-dominant hand
  (left for most). Primary uses it unchanged; mirroring left and right
  channels is a sensitivity.
- **Montage and reference.** 30 vs 41 channels, different reference. Causal
  alignment (already in half of the nets) re-centres spatial covariance per
  session, which should absorb much of this.

## Phase 0 — user checks

1. **Competition rules (checked 2026-11-08).** Terms, Rule 4: "Pre-train on
   any public dataset. Declare all of it." Public datasets may be used when
   their original terms permit competition use; original dataset licences
   remain in force; every external corpus and a compute estimate must be
   declared in the method description shipped with the final submission, and
   the top-3 audit (Rule 7) reruns the training pipeline. The organisers'
   dataset directory lists "Scherer 2015" (9 participants, 30 channels, 14 h)
   under Track 02 with no competition-use label; Dreyer 2023 is labelled
   "Alternative public data". Sources: `.personal-publish/codabench/pages/terms.md`,
   https://neural-interfaces26.github.io/tracks.html
2. **Licence (decided 2026-11-08: proceed with BNCI 2015-004, organisers not asked; the user is not competing for the cash award).** BNCI 2015-004 is CC BY-NC-ND 4.0
   (BNCI Horizon database entry and NEMAR nm000144). No page addresses
   competitions or trained models. The open questions are whether a
   prize-eligible entry is "non-commercial" and whether trained weights are
   "adapted material". Development experiments are plainly non-commercial
   research; only a submitted model depends on the answer. Recommended: ask
   the organisers to confirm, and proceed with Phases A and B meanwhile.
   Licence-clean fallbacks: Dreyer 2023 (CC BY 4.0; MI only) and Zyma 2019
   (mental arithmetic; listed for Track 02; licence to check).
3. **MOABB installed** (1.7.2 in `.venv`, 2026-11-08). The command was:

```powershell
.venv\Scripts\python.exe -m pip install "moabb>=1.7.1"
```

## Phase A — NB-089a data build (CPU, no training, about 30--60 min incl. download)

Script: `scripts/run_nb089a_build_external_cache.py` (resumable per subject,
atomic writes). Before any external data it runs a **fidelity check**: the MNE
chain applied to one public PROTEUS recording (sub-P01 ses-1 Graz run 1) must
reproduce the cached windows (`outputs/NB-056/raw_all.npz`) with max
correlation >= 0.98; this also fixes the PROTEUS channel order. If it fails,
the script stops. Window timing: MOABB's event marks trial start, the cue is at
+3 s, so windows start at +4.0 s. Run with the repo venv:

```powershell
.venv\Scripts\python.exe scripts/run_nb089a_build_external_cache.py
```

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

Script: `scripts/run_nb089_external_joint_training.py` (written 2026-11-08,
not run), structured like NB-083: one checkpoint per net and one npz per unit,
written atomically, so an interrupted run resumes. Outputs go to
`outputs/NB-089/joint/`. Expected about 2 hours on the RTX 4060 Ti (18 nets x
9 units, training sets about twice NB-083's) and about 1.5 GB of RAM.

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
.venv\Scripts\python.exe scripts/run_nb089_external_joint_training.py
```

Re-score only: add `--score-only`. Sensitivity weights: `--ext-weight 0.5`
or `2` (separate output folders; not promotable).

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
