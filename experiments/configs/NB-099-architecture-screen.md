# NB-099 — screen four untried architectures as fusion members

Status: IFNet and ATCNet run 2026-11-12, gates FAILED: fusion member IFNet LOSO +0.0043 (5/8), known +0.0053 (3/4); ATCNet +0.0015 / +0.0056. Alone (AdaBN) IFNet -0.048, ATCNet -0.116 vs the NB-083 nets. Deep4Net and EEGInceptionMI not run.

## Why

Since NB-087 every lever has been worth about +-0.01 (NB-088 to NB-098a). After the Nov 10 rerun NB-084
scores 0.734 sealed; the Track 02 board leader is 0.846, 5th 0.819, 10th 0.813. The shallow /
filter-bank family is at its ceiling, and more nets of that kind add nothing (NB-094). NB-097b showed
+0.075 LOSO locked behind label quality, so a model with different errors is the remaining source of
new information: as a fusion member here, and as a pseudo-labeller later (NB-100).

## Method

- Architectures (braindecode 1.8.1; n_chans 41, n_outputs 3, n_times 480, sfreq 120; all output
  logits, checked): Deep4Net (0.29 M parameters), ATCNet (0.06 M), EEGInceptionMI (4.4 M), IFNet
  (0.014 M). Not tried before; CTNet and EEGNet were closed early under the old protocol.
- Input: per-window per-channel z-score, raw (unaligned) windows.
- Training as NB-083: known unit (P04/P10 sessions 2/3 held out) plus the eight LOSO folds; 45 epochs,
  AdamW lr 1e-3, weight decay 1e-2, batch 64, subject-balanced loss weights; 2 seeds.
- Inference: plain, and causal AdaBN n0 30 on every BatchNorm1d/2d layer (generic wrapper; running
  sums carried across chunks within a stream, reset per stream).
- PRIMARY per architecture: fusion member. Nets part = (6 NB-083 family averages + this architecture's
  AdaBN seed mean) / 7; then 0.4 covbal + 0.1 ms/msa + 0.5 nets and prior equalisation (NB-087).
- Also reported: the architecture alone vs the NB-083 net average alone (AdaBN and plain), and error
  overlap (right where the reference is wrong / wrong where it is right).

Smoke tests: the generic causal BN equals NB-083 `causal_bn` exactly on a 4-D map; chunked equals whole
stream (1e-6); n0 = 1e12 equals eval-mode BN (4e-6). For Deep4Net, ATCNet and IFNet: changing windows
50-74 leaves windows 0-49 and the other stream bit-identical; n0 = 1e12 reproduces plain inference
(<= 7e-5); AdaBN moves the outputs. Training runs for all four (1 epoch on 1900 windows: Deep4Net 5.7 s,
ATCNet 2.0 s, EEGInceptionMI 4.3 s, IFNet 0.7 s).

## Pre-declared gate (per architecture, on the primary; paired per unit; pass if either holds)

- A: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
- B: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.

Reference: NB-087. Four architectures are tested, so a single pass must be confirmed in NB-100 (more
seeds, aligned input) before packaging.

## Commands (PowerShell, repo root)

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
.venv\Scripts\python.exe scripts/run_nb099_architecture_screen.py --archs ifnet,atc     # about 40 min
.venv\Scripts\python.exe scripts/run_nb099_architecture_screen.py --archs incep,deep4   # about 2.3 h
```

Or all at once without `--archs` (about 3 h). Re-score: `--score-only`; one unit: `--only S1`.
Resumable: one checkpoint per net in `outputs/NB-099/parts`, one npz per (unit, architecture), atomic.
RAM about 2-3 GB (raw windows); GPU memory about 1-3 GB. Check free memory first.

## If one passes

NB-100: confirm with 3 seeds and aligned input as well; then try it as the pseudo-labeller for the
covbal adaptation (NB-096 machinery). Packaging: braindecode would need to be importable in the
submission environment, or the architecture vendored into `submission.py`; check before building.
