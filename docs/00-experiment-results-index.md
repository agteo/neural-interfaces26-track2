# Track 2 experiment index

This is the portable index for Track 2 run status and conclusions. Large data,
NeuralBench caches, checkpoints, and raw job logs remain outside Git.

## Current experiment table

| ID | Dataset / split | Model | Status | Primary result | Decision |
|---|---|---|---|---|---|
| NB-000 | PROTEUS / NeuralBench debug proxy | EEGNet | completed | end-to-end Windows smoke test passed | proceed to retained public baseline |
| NB-001 | PROTEUS / subject-disjoint public proxy | EEGNet, seed 33 | completed | `test/bal_acc_stream_mean = 0.29919` | valid preliminary submission; continue the fixed-protocol seed series |
| NB-002 | PROTEUS / subject-disjoint public proxy | EEGNet, seed 34 | completed | `test/bal_acc_stream_mean = 0.28905` | retain checkpoint; run final fixed seed 35 |
| NB-003 | PROTEUS / subject-disjoint public proxy | EEGNet, seed 35 | completed | `test/bal_acc_stream_mean = 0.35608` | baseline seed series complete; screen CTNet at seed 33 |
| NB-004 | PROTEUS / subject-disjoint public proxy | CTNet, seed 33 | completed | `test/bal_acc_stream_mean = 0.34905` | promising screen; replicate CTNet at seeds 34 and 35 |
| NB-005 | PROTEUS / subject-disjoint public proxy | CTNet, seed 34 | completed | `test/bal_acc_stream_mean = 0.36059` | CTNet replication supports promotion |
| NB-006 | PROTEUS / subject-disjoint public proxy | CTNet, seed 35 | completed | `test/bal_acc_stream_mean = 0.35474` | CTNet three-seed series complete |
| NB-007 | PROTEUS / subject-disjoint public proxy | CTNet → EEGNet distillation | completed | `test/bal_acc_stream_mean = 0.29878` | negative online-teacher pilot; test cached-logit ablations |
| NB-008 | PROTEUS / subject-disjoint public proxy | EEGNet, KD weight 0 | completed | `test/bal_acc_stream_mean = 0.29472` | harness control |
| NB-009 | PROTEUS / subject-disjoint public proxy | CTNet → EEGNet, cached logits | completed | `test/bal_acc_stream_mean = 0.29871` | +0.40 points vs. control; not above NB-001 |
| NB-010 | PROTEUS / subject-disjoint public proxy | CTNet → EEGNet, cached logits | completed | `test/bal_acc_stream_mean = 0.28414` | worse at KD weight 0.2; close KD-weight branch |
| NB-011 | PROTEUS / subject-disjoint public proxy | CTNet ensemble → EEGNet | ready | pending | stronger-teacher logit screen |
| NB-012 | PROTEUS / subject-disjoint public proxy | CTNet ensemble → EEGNet | gated | pending | add feature supervision after NB-011 |

## Interpretation guardrails

- `Dreyer2026Proteus` is a public subject-disjoint development proxy, not the
  sealed competition split.
- The official task trains on earlier sessions and evaluates later sessions of
  the same participant; it forbids per-session recalibration.
- Use `test/bal_acc_stream_mean` for NeuralBench comparisons. It averages
  balanced accuracy across streamed subject/session cells.
- Do not promote an idea from one seed. First confirm it on seeds 33, 34, and
  35 with the dataset, split, budget, and preprocessing held fixed.

NB-001 is below the three-class constant-prediction reference (33.3%), but the
organizer's reported public EEGNet mean is also below chance (32.6%). One seed
cannot distinguish ordinary training variance from a regression; complete the
fixed-protocol seed-34/35 series before changing the baseline.

The completed EEGNet seed series (33/34/35) has a mean streamed balanced
accuracy of `0.31477` and sample SD of `0.03613`.

## Official-contract Benchopt series

The following Track 2 results use the public PROTEUS stream contract and its
submission-facing cell-mean balanced accuracy. They supersede NeuralBench-only
scores when choosing a package candidate.

| ID | Model / representation | Status | Cell-mean balanced accuracy | Decision |
|---|---|---|---:|---|
| NB-024 | causal running-normalization EEGNet | completed | `0.34018` | below its stateless control; close |
| NB-025 | stateless window-normalization EEGNet | completed | `0.35090` | official baseline |
| NB-026–028 | full filter-bank log covariance | completed | mean `0.42177 ± 0.00792` | first validated static representation |
| NB-029 | supervised filter-bank CSP | completed | `0.30880` | decisive negative result; close |
| NB-030–032 | OAS filter-bank log covariance | completed | mean `0.43898 ± 0.01191` | leading static family; NB-032 packaged |
| NB-033 | full + early/middle/late OAS views | completed | `0.38825` | below OAS by `0.05073`; close |
| NB-034–035 | convex heads, tangent space, PCA, band ablations (LOSO CV, 8 dev subjects) | completed | best LOSO `0.4991` (fold SD `0.126`) | no significant gain over log-Euclidean `0.4868`; no promotion; proceed to NB-036 |
| NB-036 | causal session re-centering (affine-invariant whitening, LOSO CV) | completed | LOSO `0.5408` (+`0.0540` vs `0.4868`, SE `0.015`, 7/8 folds) | first significant gain; promote to packaging candidate |
| NB-037 | NB-036 primary as a streamed Solver (deterministic head) | completed, packaged | `0.51535` | +`0.0629` over NB-032; ZIP replayed locally at `0.515352`; warm-up pending |
| NB-038 | n0, 45--70 Hz band and C refinements (LOSO) | completed | primary LOSO `0.5459` (+`0.0051`, 5/8 folds) | below the adoption bar; NB-037 unchanged |
| NB-039 | training-subject count (LOSO) and 8-subject model (official stream) | completed | LOSO k=2/4/6/7: `0.457` / `0.494` / `0.534` / `0.541`; 8-subject stream `0.50576` vs NB-037 `0.51535` | more subjects help in LOSO but not on the stream A/B; NB-037 kept |
| NB-054--055 | multiscale temporal CNN + causal covariance (LOSO / P10 guard) | completed | LOSO `0.5726` (+`0.0318`, 7/8); P10 `0.631`/`0.712` | first fusion gain |
| NB-056--064 | final-fit prep, seed ensemble, logit centering, stacking, frequency-aware, embedding alignment, augmentation, REVE rebuild | completed | NB-057 ensemble `0.5834` (not promoted); NB-058--063 closed | seeds and logit-space adaptation exhausted |
| NB-065 | balanced covariance + multiscale + Shallow-ConvNet fusion (LOSO) | completed | `0.6131` (+`0.0299` vs NB-057, 8/8) | band-power learner is the main source |
| NB-066 | NB-065 P10 guard | completed | s2 `0.7337`, s3 `0.8176` | passed |
| NB-067 | + wide Shallow and FBCNet-style learners (LOSO) | completed | `0.6318` (+`0.0187` vs NB-065, 6/8) | active LOSO candidate |
| NB-068 | NB-067 P10 guard | completed | s2 `0.7303`, s3 `0.8138` | passed |
| NB-069 | NB-067 fusion, all-public final fit and package | packaged | not scored | `submissions/NB-069-bandpower-fusion.zip`; see `docs/10-nb069-bandpower-fusion-package.md` |
| NB-070--071 | causal spatial alignment of raw windows before Shallow nets (LOSO / P10) | completed | aligned Shallow `0.6293` vs `0.5851`; blend `0.6558`; P10 session 3 `0.7934` vs `0.8338` | helps new subjects, guard failed alone |
| NB-072--073 | alignment for all nets; aligned+unaligned hybrid H | completed | all-aligned `0.6723`; H `0.6719` (+`0.0401`, 8/8); P10 `0.7670`/`0.8383` | H passes LOSO and P10 |
| NB-074 | hybrid H all-public final fit and package | packaged | not scored | `submissions/NB-074-hybrid-fusion.zip`; see `docs/11-nb074-hybrid-fusion-package.md`; not submitted |
| NB-075--077 | regularised aligned nets (channel dropout, mixup, SWA) and blend tests | completed | A+B+C ensemble `0.6629`; H2 `0.6864` (+`0.0145`, missed gate); H3 `0.6818` | blend saturated; closed |
| NB-078 | causal within-session pseudo-label adaptation of the covariance head | completed | LOSO `0.6365` vs H `0.6719` (-`0.0354`, 1/8) | confirmation bias; closed |
| NB-079 | per-participant fine-tuned specialists gated by a covariance fingerprint (P04/P10 later sessions) | completed | oracle dispatch `0.6849` vs global `0.6570` (+`0.0279`, 4/4); gated +`0.0119` (2/4); false-match 0.916 | fingerprint cannot reject unseen participants or survive session drift; closed |
| NB-080 | P04 chronological guard of global H (map validated against BIDS) | completed | P04 s2/s3 `0.5681` / `0.4709`; P10 s2/s3 `0.7516` / `0.8374` | P04 collapses on subtraction; guard must include both participants |
| NB-081 | causal AdaBN (within-session BatchNorm statistics, n0 30) on Shallow nets | completed | LOSO `+0.0050` (4/8, gate failed); known later sessions `+0.0348` (3/4); H with AdaBN on four net families known `0.7015` vs `0.6570` (4/4) | neutral for unseen, strong for known; NB-083 (AdaBN in full H, combined gate) proposed |
| NB-082 | session-shift augmentation (spatial mixing + time roll on top of channel dropout) | completed | LOSO `-0.0098` (2/8); known `-0.0069` (1/4) | closed |
| NB-083 | causal AdaBN on all six BatchNorm families of hybrid H, combined gate | completed | LOSO `-0.0090` (2/8, bound -0.01); P04/P10 later sessions `+0.0386` (3/4) | gate passed; promoted |
| NB-084 | NB-074 re-packaged with causal AdaBN inside `predict` (weights unchanged) | submitted | SEALED leaderboard `0.737`, rank 55, leader `0.838` (NB-069 `0.683`, first `0.64`, also sealed; 3 of 5 submissions used) | `submissions/NB-084-hybrid-adabn.zip`; see `docs/12-nb084-hybrid-adabn-package.md`; not submitted |
| NB-085 | per-cell diagnostic of H + AdaBN (class recall, predicted frequencies, branch scores, oracle bias bound, per-run drift) | completed | loss is subject-specific class collapse (P04 class 1, P10 class 0); oracle constant-bias bound LOSO `+0.049` (11/16 cells), known `+0.076` (7/8); no context or drift effect | opens NB-086 |
| NB-086 | label-free causal class-prior equalisation on fused H (raw, gamma 1, n0 30; grid as sensitivity) | completed | vs H_adabn30: LOSO `+0.0137` (6/8), P04/P10 later sessions `+0.0309` (4/4); all 18 grid variants positive on both scopes | combined gate passed; candidate for an inference-only re-package (NB-087) |
| NB-087 | NB-084 re-packaged with causal class-prior equalisation inside `predict` (weights unchanged) | packaged, not submitted | all local checks pass; official-stream replay `0.9987` in-sample | `submissions/NB-087-hybrid-adabn-prior.zip`; see `docs/13-nb087-hybrid-adabn-prior-package.md`; expected sealed 0.74--0.78 |
| NB-088 | causal TENT-style entropy minimisation on BatchNorm affine parameters, on top of AdaBN + equalisation | completed | primary entdiv lr 1e-3: LOSO `-0.0032` (4/8), known `-0.0211` (0/4); monotone in lr, 3e-4 neutral, 3e-3 `-0.03` / `-0.07` | gate failed; closed |
| NB-089 | external same-task data (BNCI 2015-004: word, subtraction, hand MI) joint-trained into the six BatchNorm families | closed, FAILED | NB-089a: fidelity exact (corr 1.0000), 2130 windows, 19/41 channels measured, within-BNCI LOSO `0.4656`. Phase B vs NB-087: LOSO `-0.0200` (3/8), known `-0.0379` (0/4); nets only `-0.036` / `-0.074` | external data hurts; route closed |
| NB-090 | 3-s random-crop training + 5-crop averaged inference for the six BatchNorm families | closed, FAILED | vs NB-087: LOSO `-0.0236` (1/8), known `+0.0106` (3/4); nets only `-0.011` / `+0.017` | no package |
| NB-091 | four training windows per cue from unused cue time (cues last 8 s; extras at cue+2/3/4 s) | closed, FAILED | vs NB-087: LOSO `-0.0305` (2/8), known `-0.0068` (2/4); nets only `-0.051` (0/8) | third training-data change to hurt LOSO |
| NB-092 | causal balanced assignment (Sinkhorn fixed point) replacing one-step equalisation | closed, FAILED | vs NB-087: LOSO `-0.0044` (3/8), known `+0.0042` (3/4); non-causal whole-stream bound `-0.003` / `+0.013`; oracle bias `+0.031` / `+0.040` | label-free balancing exhausted |
| NB-093 | session-specific BatchNorm in training (each batch from one session), NB-087 inference | closed, FAILED (neutral) | vs NB-087: LOSO `-0.0020` (3/8), known `-0.0013` (1/4); without AdaBN `-0.012` / `-0.025` | first training change that does not hurt |
| NB-094 | ensemble of NB-083 and NB-093 nets (36 nets), NB-087 inference | closed, FAILED | vs NB-087: LOSO `+0.0029` (5/8), known `+0.0039` (1/4) | more nets: about +0.003, within noise |
| NB-095a | pseudo-label feasibility: confident-prediction accuracy; class-centre adaptation on fused probabilities | analysis | top-30% confident 0.84 / 0.88 correct (weak subjects 0.61-0.79); probability-space adaptation fails even with true labels (LOSO `-0.014`) | adapt features, not probabilities |
| NB-095b | upper bound: covbal head refit on source + stream first half, scored on second half | analysis | fused: true labels LOSO `+0.057` (8/8), known `+0.041`; pseudo-labels `+0.013` (6/8), `+0.020` (3/4) | first label-free lever with a real LOSO signal since NB-087 |
| NB-095 | causal pseudo-label refit of the covbal head inside NB-087 | closed, FAILED | W3: LOSO `+0.0077` (5/8; second half `+0.022`, 8/8), known `-0.0063`; W10: `+0.013` / `-0.012` | real, growing LOSO signal; hurts known sessions |
| NB-096a | why NB-095 hurts: pseudo-label accuracy, selection class balance, gain over the stream | analysis | harm tracks class-skewed selection (corr `-0.41`), not label accuracy (`+0.15`); LOSO gain `-0.03` early, `+0.02`-`+0.03` in the last two fifths | balance the selection; adapt later |
| NB-096 | NB-095 with class-balanced pseudo-label selection and no refit before window 60 | closed, FAILED | primary LOSO `+0.0087` (5/8), known `-0.0036`; bal_W3 `+0.011` / `+0.003` | balancing removes the known loss; LOSO plateaus near +0.01 |
| NB-097a | covbal fusion weight rising with stream position (adapted vs unadapted covbal) | analysis, negative | every weight above 0.4 hurts (0.5: LOSO `-0.007`; ramp to 0.6: `-0.019`; 0.6: `-0.029`) | keep 0.4; not in NB-098 |
| NB-097b | upper bound: fine-tune the nets' final layer per session (true / pseudo labels) | analysis, negative for deployment | true labels fused LOSO `+0.020` (8/8), W10 `+0.033`; pseudo-labels `-0.003`; both branches true `+0.075` | information is there, own predictions cannot unlock it |
| NB-098a | stack: 36 nets + NB-096 bal_W3 adapted covbal, scored from saved outputs | analysis, FAILED | LOSO `+0.0077` (3/8), known `+0.0147` (2/4); parts alone `+0.011` / `+0.003` | small levers do not add; within noise |
| NB-099 | screen Deep4Net, ATCNet, EEGInceptionMI, IFNet as NB-087 fusion members | IFNet and ATCNet run, FAILED | fusion member: IFNet LOSO `+0.0043` (5/8), known `+0.0053`; ATCNet `+0.0015` / `+0.0056`; alone `-0.048` and `-0.116` | newer architectures are weaker alone on 2,655 windows |
| NB-100 | per-run cue balance as a causal urn prior on the NB-087 output (nominal 36,36,30x4 schedule) | analysis, FAILED | primary LOSO `+0.0025` (5/8), known `+0.0106` (3/4); true boundaries `+0.0067` / `+0.0210`; true-label ceiling `+0.0208` / `+0.0076` | run balance is worth about +0.01; even known boundaries do not reach the LOSO bar |
| NB-101 | phase-locking branch (Re of the 41 x 41 phase-locking matrix per band, covbal pipeline) as a fusion member | FAILED | fusion 0.3 cb + 0.1 new: LOSO `-0.0002` (4/8), known `+0.0051` (2/4); alone `0.492` LOSO vs covbal `0.551` | phase alone is weaker than power and adds nothing to the blend |
| NB-102 | time-delay covariance branch ([x(t); x(t+lag)] 82 x 82 OAS per band, covbal pipeline) as a fusion member | FAILED | fusion 0.3 cb + 0.1 new: LOSO `+0.0054` (5/8), known `+0.0091` (3/4); alone `0.581` / `0.620` vs covbal `0.551` / `0.565` | first feature that beats covbal alone; adding it at weight 0.1 is too small a change |
| NB-103 | replace covbal by the NB-102 delay branch in the NB-087 fusion (0.4 delay + 0.1 ms + 0.5 nets) | PASSED (gate B, with confirmation) | LOSO `+0.0066` (6/8), known `+0.0225` (4/4); re-fit at C 3e-4: `+0.0066` (6/8) / `+0.0238` (3/4) | first pass since NB-087; small and post hoc, so a user decision |
| NB-104 | order-3 delay embedding [x(t); x(t+tau); x(t+2tau)], 123 x 123 per band, in place of covbal | gate B passed, selection NOT met | vs NB-087: LOSO `+0.0105` (6/8), known `+0.0315` (4/4); vs NB-103: `+0.0039` (4/8) / `+0.0090` (3/4), needed `+0.005` LOSO | numerically best, but not separable from NB-103; NB-103 stays the candidate |
| NB-105 | NB-103 packaged: delay head fitted on all public windows, nets / alignment / AdaBN / equalisation as NB-087 | submitted | SEALED leaderboard `0.752` (balanced `0.752`, accuracy `0.752`, 567 s), rank 102; previous best NB-084 `0.734`; 4 of 7 submissions used | `submissions/NB-103-delay-adabn-prior.zip`; see `docs/14-nb103-delay-adabn-prior-package.md` |
| NB-106 | signed 0-8 Hz waveform branch (41 x 80 at 20 Hz, causal re-centring, LR) as a member of the NB-103 fusion | FAILED | alone LOSO `0.459` (< 0.50 precondition; 1-8 Hz `0.389`); member vs NB-103 LOSO `+0.0051` (6/8), known `-0.0064` (1/4) | signed slow waveform carries little; what there is sits below 1 Hz |
| NB-107 | pretrained REVE (reve-base): frozen probes and LP-FT fine-tune as a member of the NB-103 fusion | FAILED (stage 1 stop) | ft alone `0.491` on S1/S4/known (< 0.55); member vs NB-103 `-0.022` (1/6; known `-0.043`, 0/4; S1 `+0.049`); probe_chan alone `0.548`, member `-0.0055` / `+0.0034` | stateless foundation model collapses on P04 later sessions; route closed |
| NB-108 | REVE rescue: causal-aligned input + causal per-session BN head, light LP-FT, 2 seeds (post hoc) | FAILED (stage 1 stop) | alone `0.526` on S1/S4/known (< 0.58; plain BN `0.498`); member vs NB-103 `-0.026` (0/6); known `-0.035` (0/4); P04 s2/s3 alone `0.40` / `0.43` | session-adaptive head lifts REVE alone a little but it adds only errors to the fusion; REVE route closed |
| NB-109 | causal per-session, per-band scale stretch of the order-3 delay branch | FAILED (stop rule) | branch alone vs delay3 on known `+0.0003` (1/4; needs +0.01); LOSO alone `+0.0054` (7/8); member vs NB-103 `+0.0056` / `+0.0103`; vs NB-104 swap3 `+0.0017` / `+0.0013` | scale is not what the delay branch misses on known sessions; package without stretch |
| NB-111 | causal similarity-weighted refits of the order-3 delay head (training subjects weighted by raw log-covariance similarity) | FAILED (stage 1 stop) | known member vs NB-104 swap3 `+0.0013` (1/4); branch alone `+0.0078` (3/4); own subject top-weighted 2/4 (P10 yes, P04 no) | subject relevance from raw covariance is too weak a signal; NB-110 stays the candidate |
| NB-112 | NB-100 per-run urn prior (nominal schedule, unchanged) on the NB-104 swap3 fusion | gate FAIL; spare-slot bar met | vs NB-104 swap3: LOSO `+0.0025` (5/8), known `+0.0068` (3/4) | replicates NB-100's small positive effect on a new base; packaging on NB-110 is a user decision |
| NB-113 | audit: cue-order structure within runs; accuracy by stream position | structure + cold-start deficit found | P(repeat) `0.280` vs permutation null `0.312` [0.292, 0.334]; balanced 3-blocks `0.286` vs `0.245`; first 30 windows LOSO `-0.035`, known `-0.071` | weak anti-repeat order beyond the urn; early windows lose most on known sessions |
| NB-114 | single-channel fault audit and stress test of the NB-110 package | robust; guard not recommended | faults cost at most `0.004` cell-mean (in-sample); audit flags TP7 / CP5 outliers in normal public sessions | dead or noisy electrodes are not a sealed risk worth a slot |
| NB-116 | NB-110 package plus the NB-112 per-run urn prior | built + verified (spare-slot candidate) | dev vs NB-110: `+0.0025` / `+0.0068`; package == offline urn on 4 streams; sealed est. 638 s | small positive add-on for a spare slot; user decision |
| NB-115 | temper the delay3 probabilities (nested T) before fusion | FAILED | T 1.21-1.61; vs NB-104 swap3 `-0.0029` / `-0.0027`; post hoc with the urn `+0.0027` / `+0.0076` (4/4) vs NB-112 | softer delay3 alone hurts; it may help the urn, but that was not pre-declared |
| NB-117 | first-order cue-transition forward filter (NB-113 follow-up) | FAILED | vs NB-104 swap3 `+0.0009` / `-0.0013`; on top of the urn `+0.0009` / `+0.0026` | the anti-repeat order is too weak to use |
| NB-116b | NB-116 with the delay3 probabilities tempered (T 1.486) before fusion | built + verified (post hoc, spare slot) | vs NB-116 `+0.0036` (3/8 up, 5 down) / `+0.0076` (4/4); vs NB-110 `+0.0061` / `+0.0144` (4/4) | chosen after seeing NB-115; LOSO gain rests on a few folds |
| NB-118 | closed-loop prior equalisation, gamma 1.5 (NB-086's best known variant), on the NB-104 fusion | FAILED | vs NB-110 `+0.0039` / `+0.0013` (1/4); on NB-116b `-0.0014` / `-0.0040` | the old known gain does not carry over |
| NB-119 | delay3 fusion weight 0.5 (nets 0.4) | FAILED | vs NB-110 `+0.0020` / `-0.0142` (0/4); on NB-116b `-0.0021` / `-0.0129` | the nets carry the known sessions; keep 0.4 |
| NB-120 | order-4 delay embedding (164 x 164) in place of order 3 | FAILED | vs NB-110 `-0.0006` (6/8) / `-0.0001` (3/4); alone vs delay3 `+0.0034` / `+0.0016`; on NB-116b `-0.0055` / `-0.0055` | the embedding-order trend stops at 3 |
| NB-121 | delay-embedded aligned ShallowNet ([x(t); x(t+3)], 82 ch) as a 7th net family | FAILED | vs NB-110 `+0.0049` (5/8) / `-0.0091` (0/4); on NB-116b `+0.0025` / `-0.0170`; alone near the 6-family nets on LOSO, weak on P04 s2 | delay input helps unseen subjects a little, hurts P04's later sessions |
| NB-122 | subject-ID ShallowNet with causal AdaBN for known-participant dispatch (stage 1) | FAILED | known later streams identified `8/32` (P04 `0/16`); posteriors 1.00 for unseen subjects too | subject identity does not survive the session shift even after AdaBN; dispatch closed |
| NB-123 | NB-121's shD in place of the multiscale member (0.1) | FAILED | vs NB-110 `-0.0011` / `-0.0053`; on NB-116b `+0.0006` / `-0.0210` (0/4) | the weak ms member helps through diversity; a stronger but similar net does not |
| NB-125 | signed-waveform net (no band-power features) sharing the ms slot | FAILED | vs NB-110 `+0.0028` (6/8) / `-0.0001` (1/4); on NB-116b `+0.0024` / `-0.0039` | a second weak, different member adds a little on unseen subjects only |
| NB-124 | confirmation of NB-116 / NB-116b with the delay3 head re-fitted at C 3e-4 | urn CONFIRMED; temperature NOT | urn step `+0.0048` (5/8) / `+0.0135` (4/4); temperature step `-0.0005` / `-0.0068` (0/4) | NB-116 is the better-supported candidate; NB-116b's softening was specific to C 1e-3 |
| NB-126 | delay3 on each half of the window (two heads, product), averaged with d3 in the delay slot | FAILED | vs NB-116 `+0.0049` (4/8) / `-0.0025` (2/4); d3h alone vs d3 alone `+0.0588` (8/8) / `+0.0142` | within-window time course helps the covariance branch alone, not the fusion |
| NB-127 | d3h swapped for d3 in the delay slot | FAILED | vs NB-116 `+0.0073` (5/8) / `-0.0126` (1/4); no urn vs NB-110 `+0.0006` / `-0.0259` (0/4) | the stronger branch moves the usual LOSO-for-known trade-off |
| NB-128 | delay3 on each quarter of the window (four heads, product), averaged with d3 | FAILED | vs NB-116 `-0.0019` (5/8) / `-0.0075` (1/4); swap `-0.0063` / `-0.0500`; d3q alone vs d3h alone `-0.0158` / `-0.0143` | the within-window time-course gain peaks at halves |
| NB-129 | oracle bound: per-session re-fusion fitted on the first half with TRUE labels (bias, member weights, full LR) | STOP (closed) | vs NB-116 on second halves: bias `-0.0126` / `-0.0526`; weights `-0.0173` / `-0.0460`; full `-0.0085` / `-0.0595` (0/4 known) | even labelled half-session calibration does not transfer; no label-free re-fusion can help |
| NB-116 (sealed) | NB-116 package submitted (NB-110 + per-run urn) | SEALED 0.753 | cell-mean BA `0.753`, BA `0.753`, acc `0.753`, 644 s; NB-105 was `0.752` | dev gains since NB-103 (+0.006 / +0.016) barely transfer: +0.001 sealed |
| NB-130 | TSMNet-style SPD net (learned filters, BiMap, log-eig, causal session re-centering) sharing the ms slot | FAILED | alone LOSO `0.543`, P04 `0.448` (precondition 0.58 / 0.55 not met); vs NB-116 `+0.0032` (4/8) / `+0.0026` (1/4) | an SPD net from scratch is weak on 2,655 windows; review option C closed |
| NB-131 | known-participant hypothesis: cost of alignment, AdaBN and delay3 re-centering on the known units | CLOSED | known vs NB-116: unaligned nets `-0.036`, no AdaBN `-0.008`, delay3 without re-centering `-0.016` (0/4); AdaBN100 `+0.004` | every invariance step helps the known participants too; weighting is untestable on dev |
| NB-132 | LEACE erasure of subject (and session) identity from the delay3 tangent features | FAILED (no effect) | vs NB-116 `+0.0000` (3/8) / `-0.0027` (2/4); alone `+0.0009` / `-0.0017` | re-centering already removes the mean subject signal LEACE targets |
| NB-133 | interface (Graz/BrainHero) adaptation, stage 0: oracle per-interface re-centering + label-free interface detection | CLOSED | oracle `-0.0054` (3/8) / `-0.0100` (1/4); detection AUC `0.58`, run-level `0.54` | the interface is neither useful nor detectable from EEG |
| NB-134 | label-shift oracle: class-balanced causal re-centering reference with true labels (OSPDIM ceiling) | CLOSED | `+0.0037` (5/8) / `+0.0054` (3/4) on the light model | label shift barely biases the re-centering; OSPDIM cannot pay |
| NB-135 | research round on the leaders' gap + cue-order audit | NO NEW LEVER | cue agreement `0.355` vs chance `0.333` | cue order is random; literature and public repos offer nothing beyond our stack |
| NB-136 | nets trained with eyes-open rest as a fourth class | FAILED | vs NB-116 `-0.0014` (4/8) / `-0.0025` (2/4); nets alone `+0.0008` / `-0.0091` | rest data add nothing; training-data changes keep failing |
| NB-137 | confusion audit + SUB/WORD split by the nets' ratio (score-only) | FAILED | split `-0.0097` (3/8) / `-0.0449` (0/4) | SUB-WORD is the weakest pair; d3 weak alone on it but complementary in the fusion |
| NB-138 | dedicated binary SUB-vs-WORD delay3 head re-splitting d3 in NB-116 | FAILED | `+0.0042` (5/8) / `-0.0066` (0/4) | binary head no better on the pair: the boundary is not compromised, the information is missing |
| NB-139 | non-covariance features (1-Hz log-PSD, Hjorth/entropy, aperiodic) as member and SUB/WORD expert | FAILED | `+0.0004` (5/8) / `-0.0053` (1/4) | alone 0.464; pair expert 0.549 vs d3 0.619 / nets 0.743: spectral shape holds no extra SUB/WORD information |
| NB-140 | 13 narrow-band covariance (causal re-centred LR) as 4th member | FAILED | `-0.0026` (3/8) / `-0.0077` (1/4) | fine bank alone 0.535 < broad 0.551 < d3 0.583 |
| NB-141 | decision layer re-scored on within-session shuffled streams (sealed order is no longer chronological) | completed | NB-116 vs NB-110 shuffled `-0.0034` (2/8) / `+0.0004` (2/4) | urn assumes run blocks and loses under shuffle; no equalisation variant +0.015; NB-110 safer |
| NB-142 | label-free class-mean EM in a 20-dim delay3 LDA subspace (shuffled streams) | FAILED | `-0.0196` (2/8) / `-0.0239` (1/4) | true-label oracle +0.130 on the LDA second half, but EM collapses (-0.08 vs source); unlabeled clusters are not classes |
| NB-143 | smaller delay3 re-centering prior (n0 5, 10) on shuffled streams | FAILED | `+0.0013` (3/8) / `+0.0050` (3/4) | d3 alone +0.013 / +0.023 at n0 10 but washed out in the fusion |
| NB-144 | nets alignment + AdaBN prior n0 5/10 on shuffled streams (inference-only) | FAILED | `-0.0013` (2/8) / `+0.0133` (4/4) | nets alone do not gain from a smaller prior; known-only gain |
| NB-145 | self-gated order filter (label-free gate on excess prediction agreement) | FAILED | no-op on real orders; synthetic blocks `+0.004` | random-order agreement noise overlaps blocked orders; sensitive gate misfires (-0.004 to -0.018) |
| NB-146 | Shallow nets: longer training (20-150 epochs) and cosine lr + label smoothing | FAILED | `+0.0006` (5/8) / `+0.0026` (1/4) | plateau from 45 epochs; differences within retrain seed noise (~0.007) |
| NB-147 | class-mean tracking steered by the fused NB-110 posterior (shuffled streams) | FAILED | `-0.0165` (1/8) / `-0.0134` (2/4) | teacher stops the collapse on LOSO (+0.022 alone) but the low-dim LDA base is too weak to add to the fusion |
| NB-110 sealed | NB-110 (NB-104 package, no urn) submitted | sealed | `0.753` | equal to NB-116: the urn is neutral on the shuffled sealed order |
| NB-148 | NB-110 with delay3 / AdaBN / alignment priors 10, delay head refit on shuffled replay | packaged | dev shuffled `-0.0013` / `+0.0133` (NB-144) | `submissions/NB-148-delay3-n0-10-adabn-prior.zip`; see `experiments/configs/NB-148-n0-10-package.md` |
| NB-148 sealed | NB-148 submitted (cold-start priors 10) | sealed | `0.756` (620 s) | best sealed; +0.003 over NB-110 / NB-116, as predicted from shuffled dev; 7 of 7 used |

NB-027's package was accepted by Codabench warm-up at approximately `0.43`
cell-mean balanced accuracy. NB-032's OAS package has subsequently been
submitted and reported approximately `0.45`, consistent with its local public
result. These are integration confirmations on public warm-up data, not sealed
generalization estimates.

CTNet's completed seed series (33/34/35) has a mean streamed balanced accuracy
of `0.35479` and sample SD of `0.00577`, a `0.04002` absolute mean improvement
over EEGNet. CTNet is the new public baseline. NB-007's fixed `T=2.0`,
KD-weight `0.5` online-teacher pilot did not improve matched EEGNet. The next
branch is cached-logit distillation ablations, beginning with a no-KD control.

## Sources of truth

- `experiments/ledger.csv` — compact machine-readable run record.
- `experiments/configs/NB-XXX.md` — human-authored design and result record.
- `experiments/direction.md` — research rationale and priorities.
- `experiments/plan.md` — commands and promotion criteria.

| NB-149 | within-session kNN propagation of the fused NB-110 posterior (shuffled streams) | FAILED | `-0.0094` (2/8) / `-0.0264` (0/4) | kNN purity 0.49 LOSO / 0.41 known (chance 0.33) is too low; neighbours dilute the fusion, even the full-session bound loses |
| NB-150 | balanced session clustering on the NB-149 features, clusters named by the teacher | FAILED | `-0.0970` (0/8) / `-0.1376` (0/4) | clusters match classes at only 0.45 / 0.42 vs teacher 0.69 / 0.74; kill check fired |
| NB-151 | final-day variants of NB-148 on shuffled streams: delay3 n0 5; + 18 NB-093 session-BN nets (36); both | FAILED bar | d3 n0 5 `+0.0033` (5/8) / `-0.0030` (0/4); 36 nets `+0.0034` / `-0.0054`; both `+0.0021` / `-0.0028` | all three gain on LOSO but lose on known; none clears the spare-slot bar; see `experiments/configs/NB-151-153-final-day-variants.md` |
| NB-152 | final fit of 18 session-BN nets (NB-093 recipe) on all public windows | not run | - | not needed: V2 / V3 failed the NB-151 bar |
| NB-153 | spare-slot package builder (d3 n0 5 refit; appended two-set wrapper) + verify | not run | - | no variant passed NB-151, so no package built |
| NB-154 | REVE fine-tuning recipe sweep (frozen / LoRA / top-4 / LLRD / LoRA + session BN; small head, augmentation, inner-val early stop) | FAILED | best R4 alone `0.617`, member `-0.0043` (3/6), known `-0.0080` | best REVE so far (NB-108 0.526) but still below the nets alone (0.665) and negative in fusion; session elements carry the gain |
| NB-155 | NB-154 R4 REVE member: fresh seeds 2/3, chronological confirm + NB-148-config shuffled rescore | PROCEED | confirm `+0.0242` (6/8) / `-0.0053` (2/4); NB-148 config `+0.0159` (6/8) / `-0.0045` (3/4) | first REVE member to pass; gain is on unseen subjects; known neutral to slightly negative |
| NB-156 | NB-148 + REVE R4 member (0.2), package | packaged | dev NB-155 `+0.0159` (6/8) / `-0.0045` (3/4) | `submissions/NB-156-nb148-reve-r4.zip`; all checks pass; sealed time estimate 980 s; see `experiments/configs/NB-156-nb148-reve-r4-package.md` |
| NB-156 sealed | NB-148 + REVE R4 member (0.2) submitted | sealed | `0.775` (944 s; BA 0.774, acc 0.774) | best and final sealed; +0.019 over NB-148, about 6x the expected +0.003; last track-2 slot |
