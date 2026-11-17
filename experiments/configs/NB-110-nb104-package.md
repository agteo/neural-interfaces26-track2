# NB-110 — NB-104 package (order-3 delay branch)

Status: BUILT AND VERIFIED 2026-11-17 (run by Claude at the user's request), not submitted. Final fit: checks 1-3 pass (cov rel err 0, features 4.5e-08, nets identical), 93 s. Verify: all checks True, s/window 0.053 vs NB-103 0.049, sealed estimate 621 s. Official replay (seed 42, in-sample streams 3,4,5,10): runs cleanly, 1.000. weights.pt sha256 C92BF60ACFE53A20774F597D817D1F9ADBA12831B3751A26AFBE9CFB689D98E6; submission.py sha256 618681199B539A8031EB62A7A38F5B22A52650A8C9EAB8E2FF4816AD686A9C14. Logs: outputs/NB-110-*.log. ZIP built 2026-11-17 (submission.py + weights.pt at the root, contents byte-checked): submissions/NB-104-delay3-adabn-prior.zip, 5,116,405 bytes, sha256 80F7FBA2495ACB64FE7268211E8F4DD06A37A04656876E2579884604BFB4196B. Held, not submitted (user).

## Why

Fable review (2026-11-16), rank 1. Only the best eligible score counts, so a slot still unused on
Nov 21 is worth nothing. NB-104 has the best development scores: vs NB-087 LOSO +0.0105, known
+0.0315 (gate B passed); vs NB-103 +0.004 LOSO and +0.009 known (selection bar of +0.005 LOSO not
met). Fable's odds: about 60% that it beats 0.752 sealed, expected +0.003 to +0.01, about 3% for
+0.02 or more. Whether to submit it is the user's decision.

## Package

- `submissions/NB-104-delay3-adabn-prior/submission.py` (gitignored): NB-103's file with the order-3
  embedding `[x(t); x(t + lag); x(t + 2 lag)]` (123 x 123, same lags) and an optional NB-109 stretch
  (`use_stretch`, off unless fitted with `--stretch`).
- `scripts/run_nb104_final_fit.py`: fits only the delay head, on all 2,655 public windows replayed
  through the package's own `_step`, at C 1e-3 with subject-balanced weights. Nets and alignment prior
  are copied bit-identical from NB-103. Checks before saving:
  - package covariances vs the `feat_delay3.npy` cache, relative error < 1e-4;
  - package features vs the offline NB-104 pipeline, < 1e-6 (with `--stretch`, also vs NB-109);
  - nets and alignment prior identical to NB-103.
- `--stretch` writes a separate package, `submissions/NB-104-delay3-stretch-adabn-prior/`. Use it only
  if NB-109 passes and confirms.
- `scripts/verify_nb104_package.py`: the NB-103 checks against the NB-103 package, plus per-window
  timing vs NB-103 and a sealed-duration estimate (NB-103 took 567 s; the limit is 3,600 s).

## Stop rule

Any failed check, a parity difference above 1e-6, a replay failure, or a sealed-duration estimate above
1,800 s means: do not submit, NB-103 stands.

## Cost

CPU. About 4 GB RAM peak (features 2,655 x 53,382 float64 = 1.1 GB; the cache is memory-mapped). Final
fit about 10-20 min; verify a few minutes; the replay about 10-20 min.

## Commands

Check free RAM (at least 5 GB).

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
.venv\Scripts\python.exe scripts/run_nb104_final_fit.py
.venv\Scripts\python.exe scripts/verify_nb104_package.py
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
.venv\Scripts\python.exe scripts/replay_official_stream.py --package submissions/NB-104-delay3-adabn-prior
```

The ZIP (`submission.py` and `weights.pt` at the root) is built only after the user decides to submit.
