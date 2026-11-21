# Track 2 execution plan

## Phase 0 — environment and cache readiness

Completed: Python 3.12 `uv` environment, CUDA-capable PyTorch, PROTEUS
download/cache preparation, and the Windows NeuralBench debug smoke test.

The Windows environment must use the pinned compatibility set:

```powershell
uv pip install --reinstall -r requirements\core.txt
```

Verify CUDA before a training run:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## Phase 1 — public EEGNet baseline (run tomorrow)

From the project root with `(.venv)` active:

```powershell
python scripts\run_nb001_eegnet.py
```

The launcher intentionally differs from the generic CLI:

- forces in-process execution for Windows compatibility;
- uses `num_workers=0`, the stable low-RAM profile from Track 1;
- retains `best.ckpt` rather than deleting it at exit; and
- writes a resolved config, environment snapshot, and compact run-folder
  reference under
  `SAVE_DIR\NB-001\<timestamp>\`.

Completed on 2026-10-29: `test/bal_acc_stream_mean = 0.29919`, selected
checkpoint retained, 78.0 seconds reported training time. The score is below
the 33.3% constant-class reference, but so is the organizer's 32.6% public
EEGNet reference. The preliminary submission was accepted. Continue with the
fixed seed series before diagnosing or changing this baseline.

**Exit criterion:** the checkpoint exists and the complete baseline record is
filled in. A seed-33 score alone is not a model-selection result.

## Phase 2 — baseline replication

Completed: seed 34 (`0.28905`) and seed 35 (`0.35608`) used the same protocol
as NB-001. The seed-33/34/35 mean is `0.31477` with sample SD `0.03613` for
`test/bal_acc_stream_mean`. The variance makes single-run architecture claims
unsafe, but the frozen EEGNet baseline is now sufficient for controlled
comparison.

## Phase 3 — controlled research

Completed: CTNet scored `0.34905`, `0.36059`, and `0.35474` at seeds 33, 34,
and 35, respectively. Its mean is `0.35479` with sample SD `0.00577`, compared
with EEGNet's `0.31477 ± 0.03613`; CTNet is now the public baseline. Avoid a
broad hyperparameter search against the public proxy.

## Phase 4 — approved distillation branch

The CTNet seed-series gate was met. The CTNet-to-EEGNet seed-33 distillation pilot
using frozen teacher logits from training windows only. The student must use
the unmodified streamed submission interface and cannot depend on the teacher
at inference. This branch targets generalization and compact deployment, not
faster training. Its complete protocol and leakage safeguards are in
`experiments/configs/NB-007-distillation.md`.

NB-007 scored `0.29878`, below matched EEGNet seed 33 (`0.29919`). The
subsequent no-KD control and cached/ensemble/feature variants (NB-008--NB-012)
did not reverse that result: the best ensemble-teacher score was `0.28499`.
The distillation branch is closed. CTNet remains the public baseline; next,
evaluate a direct three-checkpoint CTNet logit ensemble before considering a
new CTNet-only ablation.

## Phase 5 — leave-one-subject-out measurement and convex heads

Development metric changes from the public stream score to leave-one-subject-out
(LOSO) cell-mean balanced accuracy over the 8 train+val subjects; the public test
split is a single untouched check per configuration (see
`experiments/direction.md`, "Revised direction (2026-11-01)").

Commands (resumable; the CSV is the checkpoint):

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
.venv\Scripts\python.exe scripts\cache_oas_covariances.py
.venv\Scripts\python.exe scripts\run_nb034_convex_head_cv.py --bands all7
.venv\Scripts\python.exe scripts\run_nb034_convex_head_cv.py --bands no_45_70,no_1_4 --heads lr:0.001 --pcas 0
```

Outputs live under `tracks/bci_decoding/outputs/NB-034/`. Record: ledger row
NB-034 and `experiments/configs/NB-034-035-convex-head-cv.md`. Promote a change
only if it wins LOSO on paired folds.

Completed 2026-11-01 (26 configs); no promotion. Next: NB-036.

## Phase 6 — causal session re-centering (NB-036)

Design in `experiments/configs/NB-036-session-recentering.md`; same LOSO
protocol and LR C=1e-3 head as Phase 5. Needs a cache that also stores each
window's BIDS run (acquisition order). Commands (resumable):

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
$env:NEURALBENCH_EXTRACT_CPUS = "1"
.venv\Scripts\python.exe scripts\cache_oas_covariances.py --out tracks\bci_decoding\outputs\NB-036\oas_cov_run.npz
.venv\Scripts\python.exe scripts\run_nb036_session_recentering_cv.py
```

Completed 2026-11-01: primary `ai_causal_n30` LOSO `0.5408` vs `0.4868`
(`+0.054`, 7/8 folds); all pre-declared rules pass. Next: NB-037 (package it).

## Phase 7 — package the NB-036 primary (NB-037)

Design and pre-declared acceptance in
`experiments/configs/NB-037-session-recentered-solver.md`. Commands (clear any
stale `COMPET_SUBMISSION_DIR` first):

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
$env:NEURALBENCH_EXTRACT_CPUS = "1"
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
.venv\Scripts\python.exe tracks\bci_decoding\test_recentered_oas.py
benchopt run tracks/bci_decoding --config experiments/configs/training_nb037_session_recentered.yml
```

Completed 2026-11-01: official cell-mean `0.5154` (NB-032: `0.4525`); acceptance
criteria pass. Next: package from a fresh folder, local replay, then NB-038.

## Phase 8 — bounded re-centering refinements (NB-038)

Design and pre-declared adoption rule in
`experiments/configs/NB-038-recentering-refinements.md`; LOSO only, no public
test scoring. Commands (resumable):

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
.venv\Scripts\python.exe scripts\run_nb038_recentering_refinements_cv.py
.venv\Scripts\python.exe scripts\run_nb038_recentering_refinements_cv.py --summary-only
```

Completed 2026-11-01: primary `+0.005` (5/8 folds), below the adoption bar; NB-037 unchanged.

## Phase 9 — more training subjects (NB-039)

Design, parity gate and pre-declared acceptance in
`experiments/configs/NB-039-more-training-subjects.md`. NB-039a (LOSO learning
curve) and NB-039b (offline fit with a parity check against NB-037's weights)
run after or alongside NB-038; they use different output folders.

## Phase 10 — robust causal reference update (NB-040)

NB-040 tests whether a source-calibrated Huber cap on large covariance
innovations makes causal re-centering less vulnerable to artifact windows or
abrupt non-task shifts. The base model, cache, LOSO folds, metric, and head are
fixed to NB-036/037. The public test stream is not read during model selection.
See `experiments/configs/NB-040-robust-session-reference.md` for the frozen
primary and adoption rule.

## Phase 11 — OOF failure-mode audit (NB-041)

NB-041 is a diagnostic-only analysis of NB-040's already saved `base` OOF
predictions. It does not fit a classifier, access the public-test split, or
select a submission. It reports per-class recall, pre-declared session-position
bins, causal-reference motion, and source-calibrated covariance-outlier strata.
See `experiments/configs/NB-041-oof-failure-mode-audit.md`.

## Phase 12 — tangent-feature artifact guard and P10 diagnostic (NB-042/043)

NB-042 clips only excessive *current-window* tangent-space covariance features,
using source-derived q99 band scales. It keeps the NB-037 reference update
unchanged. NB-043 is a non-selection chronological diagnostic: train on the
available session-1 development streams and report P10 sessions 2 and 3 after
validating the stream-to-BIDS-session map. Neither script reads the public test
split.

## Phase 13 — known-participant composition diagnostic (NB-044)

NB-044 compares a global session-1 fit with and without P10 session 1, plus a
P10-only attribution control, while holding P10 sessions 2/3 out. It is an
offline diagnostic only; see `experiments/configs/NB-044-known-participant-training-composition.md`.

## Phase 14 — all-public final-fit integration check (NB-045)

Fit the frozen NB-037 pipeline on all permissible public labelled data, package
it in a fresh folder, and verify inference-only replay plus reset/deep-copy
behaviour. This is not a model-selection run; NB-037 remains the fallback.

## Phase 15 — projected-SPD causal representation screen (NB-046)

NB-046 is the first higher-capacity branch after NB-045: a compact learned
spatial projection trained with subject-balanced loss and causal SPD
normalization, judged by the original LOSO protocol. It must clear the fixed
promotion gate before the P10 chronology guard or any package work. See
`experiments/configs/NB-046-projected-spd-causal-screen.md`.

## Phase 16 — causal Riemannian prototype screen (NB-047)

NB-047 retains the full covariance matrices but replaces the high-dimensional
linear feature vector with bandwise distances to source class prototypes after
causal re-centering. It is a deterministic, low-parameter geometry test; see
`experiments/configs/NB-047-causal-riemannian-mdm.md`.

## Competition path

NeuralBench develops the model; Benchopt/Codabench validates the submission
contract. Once a checkpoint is worth packaging, use the Track 2 bridge and
local Benchopt workflow in `tracks/bci_decoding/README.md`. Do not package or
upload a debug-only checkpoint.


## Phase 17 � diverse-learner fusion and band-power nets (NB-065 to NB-069)

NB-065/067 save per-fold probabilities (`outputs/NB-065`, `NB-067`) so blends are
evaluated offline with `scripts/analyze_nb065.py` / `analyze_nb067.py`. Promotion
needs +0.01 (+0.015 for new families) with >=5/8 folds and a P10 guard
(`run_nb066/068_*_p10_guard.py`). NB-069 fits and packages the frozen blend with
`scripts/run_nb069_final_fit_nets.py` and `run_nb039_offline_fit.py --subjects all
--subject-balanced`. Next: causal re-centering of band-power inputs and more
band-power architectures (NB-070+).

## Phase 18 � alignment, hybrid and regularisation (NB-070 to NB-077)

Per-fold probabilities are saved in `outputs/NB-070`, `NB-072`, `NB-075`, `NB-077`
and P10 probabilities in `NB-073`, `NB-076`, so blends are scored offline with
`scripts/analyze_nb07*.py`. NB-074 fits and packages hybrid H
(`run_nb074_final_fit_aligned.py` plus NB-069 nets). Candidates: H (LOSO 0.6719,
P10 passed, packaged), H2 (0.6864, missed gate by 0.0005, no P10). Open options:
within-session pseudo-label adaptation, external pretraining; both need user input.

## Phase 19 - known-participant specialists and P04 guard (NB-078 to NB-080)

NB-078 (pseudo-label adaptation) and NB-079 (fingerprint-gated specialists,
`run_nb079_known_participant_specialists.py`, scored by `analyze_nb079.py`) are
closed. NB-080 (same script, global H on P04/P10 sessions 2/3) is the new
two-participant chronological guard; the validated P04 map is
`experiments/configs/NB-080-p04-stream-map.csv`. Guards from now on report P04
and P10 later sessions together.

## Phase 20 - causal AdaBN and session-shift augmentation (NB-081, NB-082)

`run_nb081_082_adabn_shift_aug.py` trains Shallow B / Baug nets for LOSO and the
known configuration and scores each plain and with causal AdaBN;
`analyze_nb081_082.py` reports both experiments. AdaBN is the live lead for the
known half (NB-083 next); augmentation is closed.

## Phase 21 - AdaBN in the full hybrid and package (NB-083, NB-084)

`run_nb083_adabn_full_hybrid.py` (resumable; LOSO retrains sh/shB/fb x raw/aligned;
known configuration re-scores NB-079 checkpoints) and `analyze_nb083.py` print the
combined-gate verdict. NB-084 = `submissions/NB-084-hybrid-adabn/` built from the
NB-074 weights plus an AdaBN `submission.py`; `verify_nb084_package.py` checks
parity, batching, reset and deep copy. Leading candidate; not submitted.

## Phase 22 - cell diagnostic and causal prior equalisation (NB-085, NB-086)

`run_nb085_cell_diagnostic.py` (analysis only on the saved NB-083/065/072/079
probabilities; `outputs/NB-085/cells_nb085.csv`, `runs_nb085.csv`) reports per
stream x context cell recall, predicted class frequencies, branch scores, an
oracle constant-bias bound and per-run accuracy. `run_nb086_causal_prior_equalisation.py`
scores causal class-prior equalisation on fused H (primary raw gamma 1, n0 30;
`outputs/NB-086/results_nb086.csv`) and prints the combined-gate verdict (PASS).
Next: NB-087 inference-only re-package of NB-084 with the equalisation in
`predict`, parity-checked and replayed with `scripts/replay_official_stream.py`.

## Phase 23 - NB-087 package

`submissions/NB-087-hybrid-adabn-prior/` = NB-084 `submission.py` plus causal
class-prior equalisation (PRIOR_N0 30, PRIOR_GAMMA 1) in `predict`; `weights.pt`
identical. `scripts/verify_nb087_package.py` checks parity with `run_nb086_*`,
batching, reset and deep copy; `scripts/replay_official_stream.py --package
submissions/NB-087-hybrid-adabn-prior` (run with `.venv` and `TRACK2_DATA_DIR`)
replays it under the organisers' evaluator. Leading candidate; not submitted.

## Phase 24 - causal test-time entropy minimisation (NB-088)

`run_nb088_causal_tta_entropy.py` (resumable; no retraining; NB-083 / NB-079
checkpoints) adapts the BatchNorm affine parameters per stream with one Adam
step per window (ent / entdiv, lr 3e-4 to 3e-3) on top of causal AdaBN, and
scores H + NB-086 equalisation against the NB-087 configuration under the
combined gate (primary entdiv, lr 1e-3). See
`experiments/configs/NB-088-causal-tta-entropy.md`. If it passes, fold into the
NB-087 package as an inference-only change.
Outcome (2026-11-08): NB-088 failed the combined gate (LOSO -0.0032, known
-0.0211, 0/4); closed. NB-087 remains the held base.

## Phase 25 - external same-task data (NB-089, planned)

Plan only: `experiments/configs/NB-089-external-mental-task-data.md`. Phase 0
(user): confirm the external-data rule on Codabench, accept the BNCI 2015-004
licence, `pip install "moabb>=1.7.1"` into `.venv`. Phase A
`run_nb089a_build_external_cache.py` (to write), Phase B
`run_nb089_external_joint_training.py` (to write), Phase C NB-090 final fit.

## Phase 26 - per-run urn prior (NB-100)

`run_nb100_run_urn_prior.py` (saved outputs only, CPU, under a minute)
applies an exact causal per-run urn prior to the NB-087 output. Primary: nominal
schedule 36,36,30,30,30,30, tau 1. See `experiments/configs/NB-100-run-urn-prior.md`.
Outcome (2026-11-13): FAILED (LOSO +0.0025, 5/8; known +0.0106, 3/4). True
boundaries +0.0067 / +0.0210. Closed; no boundary detector. NB-087 remains the
held base. Next: NB-101 / NB-102 shared feature cache.

## Phase 27 - phase-connectivity branch (NB-101)

`build_nb101_feature_cache.py` (shared with NB-102; covariance reproduction
check) and `run_nb101_phase_connectivity.py` (covbal pipeline on Re of the
phase-locking matrix; about 2 min CPU). See
`experiments/configs/NB-101-phase-connectivity.md`. Outcome (2026-11-13):
FAILED (LOSO -0.0002, 4/8; known +0.0051, 2/4); branch alone 0.492 vs covbal
0.551. Closed. Next: NB-102.

## Phase 28 - time-delay covariance branch (NB-102)

`run_nb102_delay_covariance.py` (shared cache `--feature delay`; covbal
pipeline on 82 x 82 delay-embedded OAS covariances; about 1-1.5 h CPU, 4.5 GB).
See `experiments/configs/NB-102-delay-covariance.md`. Outcome (2026-11-13):
FAILED (LOSO +0.0054, 5/8; known +0.0091, 3/4). Branch alone 0.581 / 0.620 vs
covbal 0.551 / 0.565. NB-100 to NB-102 all closed; NB-087 remains the held base.

## Phase 29 - delay branch in place of covbal (NB-103)

`run_nb103_delay_swap.py` (scores from NB-102 outputs; `--refit` re-fits the
delay branch at C 3e-4 for confirmation, about 1-1.5 h CPU). See
`experiments/configs/NB-103-delay-swap.md`. Outcome (2026-11-13): PASSED gate B
(LOSO +0.0066, 6/8; known +0.0225, 4/4); confirmation +0.0066 / +0.0238 (3/4).
Packaging is the user decision.

## Phase 30 - order-3 delay embedding (NB-104)

`build_nb101_feature_cache.py --feature delay3` (123 x 123, .npy) and
`run_nb104_multilag_delay.py` (band-by-band featurize; about 17 min CPU, 5 GB).
See `experiments/configs/NB-104-multilag-delay.md`. Outcome (2026-11-14): gate B
passed vs NB-087 (LOSO +0.0105, known +0.0315); selection vs NB-103 not met
(LOSO +0.0039 < +0.005). NB-103 stays the candidate.

## Phase 31 - NB-103 package (NB-105)

`scripts/run_nb103_final_fit.py` (delay head, all public windows; checks 1-3),
`scripts/verify_nb103_package.py`, then
`scripts/replay_official_stream.py --package submissions/NB-103-delay-adabn-prior`
with TRACK2_DATA_DIR set. See `docs/14-nb103-delay-adabn-prior-package.md`.
Outcome (2026-11-14): submitted, SEALED 0.752, rank 102 (NB-084 0.734).
4 of 7 sealed submissions used.

## Phase 32 - signed low-frequency branch (NB-106)

`run_nb106_time_domain_branch.py` (0-8 Hz signed waveform at 20 Hz, causal per-session
re-centring, covbal-style LR; CPU, about 10 min). Member 0.3 delay + 0.1 td + 0.1 ms +
0.5 nets vs NB-103; precondition td alone LOSO >= 0.50; gate A or B. See
`experiments/configs/NB-106-time-domain-branch.md`.

## Phase 33 - pretrained REVE screen (NB-107)

`run_nb107_reve_screen.py`: frozen-probe arms (secondary) and an LP-FT fine-tune
(primary), member 0.35 delay + 0.1 ms + 0.35 nets + 0.2 REVE vs NB-103. Stage 1 on
S1, S4 and known (ft alone >= 0.55 and member >= NB-103), then all folds and gate A
or B. GPU. See `experiments/configs/NB-107-reve-screen.md`.

Outcome of NB-106 (2026-11-15): FAILED. td alone 0.459 LOSO (precondition
0.50 not met); member vs NB-103 LOSO +0.0051 (6/8), known -0.0064 (1/4).
Closed. Next: NB-107.

Outcome of NB-107 (2026-11-15): FAILED at stage 1 (ft alone 0.491 < 0.55;
member vs NB-103 -0.022, 1/6; known -0.043, 0/4). Frozen probes also failed
(probe_chan -0.0055 / +0.0034). Closed.

## Phase 34 - REVE rescue with a session-adaptive head (NB-108)

`run_nb108_reve_session_adaptive.py`: causal-aligned input, REVE features ->
causal per-session BatchNorm -> linear; LP 5 + FT 3 epochs, 2 seeds; GPU.
Stage 1 on S1, S4, known (alone >= 0.58, member >= NB-103, known >= -0.01).
See `experiments/configs/NB-108-reve-session-adaptive.md`.

Outcome (2026-11-15): FAILED at stage 1 (alone 0.526; member -0.026, 0/6;
known -0.035, 0/4). REVE route closed.

## Phase 35 - delay-branch re-stretch (NB-109)

`run_nb109_delay_stretch.py` (order-3 delay branch, causal per-session scale per
band; CPU, about 20 min, 5 GB). Stop rule on known first (branch alone >= +0.01,
3/4 up vs delay3 alone); primary 0.4 stretch3 + 0.1 ms + 0.5 nets vs NB-103,
gate A or B, fold-in >= 0 vs NB-104 swap3, confirmation at C 3e-4. See
`experiments/configs/NB-109-delay-stretch.md`.

## Phase 36 - NB-104 package (NB-110)

`run_nb104_final_fit.py` (optionally `--stretch`), `verify_nb104_package.py`,
then `replay_official_stream.py --package submissions/NB-104-delay3-adabn-prior`
with TRACK2_DATA_DIR set. See `experiments/configs/NB-110-nb104-package.md`.

Outcome of NB-109 (2026-11-17): FAILED stop rule (known branch alone +0.0003,
1/4). Not folded in. NB-110 proceeds without --stretch.

NB-110 (2026-11-17): built and verified (est. 621 s sealed); ZIP built, held.

## Phase 37 - similarity-weighted delay head (NB-111)

`run_nb111_similarity_weighted_delay.py`: causal refits of the order-3 delay head
at T = 30/60/100/150 with training subjects weighted by raw log-covariance
similarity to the session. Reference NB-104 swap3 (the NB-110 candidate). Stage 1
on known (member >= +0.01, 3/4 up; own subject top-weighted in >= 3/4), then gate
A or B, confirmation at C 3e-4. CPU, about 6 GB RAM, 25-35 min. See
`experiments/configs/NB-111-similarity-weighted-delay.md`.

Outcome of NB-111 (2026-11-17): FAILED stage 1 (known member vs swap3 +0.0013,
1/4; own subject top 2/4). Closed.

## Phase 38 - urn on NB-104 and sequence/position audit (NB-112, NB-113)

`run_nb112_urn_on_delay3.py` (score-only): gate FAIL vs NB-104 swap3 (+0.0025 /
+0.0068), spare-slot bar met. `run_nb113_sequence_position_audit.py`: weak
anti-repeat order (P(repeat) 0.280 vs 0.312); first-30 windows -0.035 / -0.071.

## Phase 39 - fault stress test and urn package (NB-114, NB-116)

`run_nb114_channel_fault_audit.py`: faults cost <= 0.004; no guard recommended.
NB-116 = NB-110 + urn: `submissions/NB-104-delay3-urn-adabn-prior` (same weights),
`verify_nb116_package.py` (package == offline urn), then the official replay.

## Phase 40 - delay temperature and transition filter (NB-115, NB-117)

`run_nb115_delay_temperature.py`: FAILED (-0.0029 / -0.0027); post hoc with the urn
+0.0027 / +0.0076. `run_nb117_transition_filter.py`: FAILED (+0.0009 / -0.0013).

NB-116b (2026-11-17): NB-116 + delay3 temperature T 1.486 (post hoc).
`submissions/NB-104-delay3-temp-urn-adabn-prior`, `verify_nb116b_package.py`, replay ok, ZIP held.

## Phase 41 - decision-layer checks (NB-118, NB-119)

`run_nb118_119_decision_layer.py`: closed-loop gamma 1.5 FAILED (+0.0039 / +0.0013);
delay3 weight 0.5 FAILED (+0.0020 / -0.0142).

## Phase 42 - order-4 delay embedding (NB-120)

`build_nb101_feature_cache.py --feature delay4` then `run_nb120_order4_delay.py`
(memory-light; about 6 GB RAM, 35-50 min). Reference NB-110; gate A or B, or
non-inferior (LOSO >= +0.005, known >= 0). Queued 2026-11-17 to start when >= 9 GB
RAM is free. See `experiments/configs/NB-120-order4-delay.md`.

Outcome of NB-120 (2026-11-17): FAILED (swap4 vs NB-110 -0.0006 / -0.0001). Order 3 stays.

## Phase 43 - delay-embedded net (NB-121)

`run_nb121_delay_input_net.py` (GPU, about 6 min): FAILED (+0.0049 / -0.0091 vs NB-110).

## Phase 44 - subject-ID dispatch, stage 1 (NB-122)

`run_nb122_subject_id_stage1.py` (GPU, about 2 min): FAILED (P04 0/16 identified). Closed.

NB-123 (2026-11-18): shD in the ms slot FAILED (-0.0011 / -0.0053 vs NB-110).

NB-125 (2026-11-19): signed-waveform net in the ms slot FAILED (+0.0028 / -0.0001 vs NB-110).

NB-124 (2026-11-19): urn confirmed at C 3e-4 (+0.0048 / +0.0135); temperature NOT (-0.0005 / -0.0068). Lead candidate: NB-116.

## Phase 45 - within-window time course (NB-126/127)

`build_nb101_feature_cache.py --feature delay3h`, then `run_nb126_half_window_delay.py` (CPU, about 17 min): FAILED (+0.0049 / -0.0025 vs NB-116).

`run_nb127_half_window_swap.py` (score-only): FAILED (+0.0073 / -0.0126 vs NB-116).

`build_nb101_feature_cache.py --feature delay3q`, then `run_nb128_quarter_window_delay.py` (CPU, about 39 min): FAILED (-0.0019 / -0.0075 vs NB-116). Direction closed.

`run_nb129_session_refusion_oracle.py` (score-only): STOP, true-label per-session re-fusion loses to NB-116. Closed.

NB-116 sealed 2026-11-19: 0.753 (NB-105 0.752), 644 s.

`run_nb130_spd_net_member.py` (GPU, about 7 min): FAILED (precondition not met; +0.0032 / +0.0026 vs NB-116).

`run_nb131_invariance_cost_audit.py` (score-only) and `run_nb131b_delay3_invariance_known.py` (CPU, about 5 min): CLOSED, invariance helps the known units too.

`run_nb132_leace_subject_erasure.py` (CPU, about 25 min): FAILED, no effect (+0.0000 / -0.0027 vs NB-116).

`run_nb133_interface_stage0.py` (CPU, about 4 min): CLOSED, oracle per-interface re-centering -0.005 LOSO; interface not detectable (AUC 0.58).

`run_nb134_label_shift_recentering_oracle.py` (CPU, about 3 min): CLOSED, true-label balanced reference only +0.004 LOSO.

NB-135 research round (analysis only): no new lever; cue order random across runs.

`run_nb137_confusion_audit.py` + `run_nb137b_pair_split.py` (score-only): SUB-WORD weakest pair; nets-ratio split FAILED.

`run_nb136_rest_class_nets.py` (GPU, about 65 min): FAILED, -0.0014 / -0.0025 vs NB-116.

`run_nb138_sub_word_expert.py` (CPU, about 10 min): FAILED, +0.0042 / -0.0066 vs NB-116.

`run_nb139_sub_word_spectral_shape.py` (CPU, under 1 min): FAILED, +0.0004 / -0.0053 vs NB-116.

`run_nb140_fine_filterbank_cov.py` (CPU, about 5 min): FAILED, -0.0026 / -0.0077 vs NB-116.

`run_nb141_shuffled_stream_rescore.py` (score-only, about 1 min): urn loses on shuffled streams; NB-110 safer.

`run_nb142_class_mean_em.py` (CPU, about 15 min, 3.5 GB): FAILED, -0.0196 / -0.0239 vs shuffled NB-110.

`run_nb143_shuffled_cold_start.py` (CPU, about 25 min): FAILED, +0.0013 / +0.0050 vs shuffled NB-110.

`run_nb144_shuffled_adabn_cold_start.py` (GPU inference, about 15 min): FAILED, -0.0013 / +0.0133.

`run_nb145_self_gated_order_filter.py` (score-only, seconds): FAILED recovery check.

`run_nb146_training_recipe.py` (GPU, about 80 min): FAILED, +0.0006 / +0.0026 vs NB-110.

`run_nb147_teacher_class_means.py` (CPU, about 15 min per seed): FAILED at seed 0, -0.0165 / -0.0134.

`run_nb148_final_fit.py` + `verify_nb148_package.py` + official replay: NB-148 package built and verified (ZIP sha256 E0A79270...).

`run_nb149_session_knn_propagation.py` (CPU, about 10 min incl. cache) and `run_nb150_balanced_session_clustering.py` (CPU, under 1 min): both FAILED, -0.0094 / -0.0264 and -0.0970 / -0.1376.

`run_nb151_final_day_variants.py` (GPU, about 35 s with caches): no variant passed the spare-slot bar; NB-152 / NB-153 not run.

`run_nb154_reve_ft_sweep.py` (GPU, stage 1 about 22 min for five recipes): FAILED, no recipe advanced (best R4 alone 0.617, member -0.0043).

`run_nb156_final_fit.py` (GPU, about 7 min) + `verify_nb156_package.py` + official replay + ZIP check: NB-156 package built and verified (ZIP sha256 C51ADFE7...).

NB-156 submitted 2026-11-21: sealed 0.775 (944 s). Track 2 sealed slots exhausted; plan complete.
