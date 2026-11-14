# NB-106 — signed low-frequency time-domain branch

Status: CLOSED 2026-11-15, FAILED. td alone LOSO 0.459 (< 0.50 precondition); member vs NB-103 LOSO +0.0051 (6/8), known -0.0064 (1/4). 1-8 Hz alone 0.389.

## Why

Since NB-087, every branch works on power or covariance. The covariance branches discard sign and
phase, the Shallow / FB nets use log-power, and the multiscale net ends in a global average pool. No
member sees the signed, time-locked waveform. Two observations suggest that waveform may carry class
information: feedback starts inside the window, at cue + 3 s, and dropping 1-4 Hz hurt earlier. The
Fable review (2026-11-14) ranks this second: it is cheap, and it is the only information source not
yet tested. Expected gain is probably zero, with a small chance of a large one.

## Branch (`scripts/run_nb106_time_domain_branch.py`)

Per window:
1. Remove the channel mean.
2. Band-pass with an FFT brick wall over `[lo, 8)` Hz.
3. Decimate by averaging blocks of 6 samples (20 Hz), giving 41 x 80 = 3,280 signed values.
4. Re-centre causally per session, as covbal does. The reference starts at the training mean, with
   weight 30, and is updated with every window, the current one included. The script checks that
   later windows cannot change earlier features.
5. Standardise on the training rows, then fit `LogisticRegression(C=1e-3, max_iter=1000)` with
   `group_weights(subject)`.

| Variant | lo | re-centring | role |
|---|---|---|---|
| `td` | 0 Hz | yes | primary branch |
| `td1` | 1 Hz | yes | sensitivity: is the gain within-window drift? |
| `td_nrc` | 0 Hz | no | sensitivity: is re-centring needed? |

## Pre-declared

Reference: **NB-103** (submitted, sealed 0.752), `equalise(0.4 delay + 0.1 ms + 0.5 nets)`, gamma 1,
n0 30.

- **PRIMARY:** `equalise(0.3 delay + 0.1 td + 0.1 ms + 0.5 nets)`.
- **Precondition:** `td` alone has a LOSO mean of at least 0.50. NB-101 showed that a branch much
  weaker than covbal (0.551) adds nothing.
- **Gate** vs NB-103 (paired per unit; pass if either holds):
  - A: LOSO >= +0.02 with >= 5/8 up, and known >= -0.01.
  - B: LOSO >= -0.01, and known >= +0.02 with >= 3/4 up.
- A pass needs a confirmation re-fit at C 3e-4, as NB-103 had, before any packaging. Packaging is
  the user's decision.
- Sensitivity, not promotable: the same fusion with `td1` and with `td_nrc`; the branches alone vs
  delay and covbal alone; error overlap with NB-103.

## Cost

CPU only, 4 threads. About 1.5 GB RAM: raw windows 0.2 GB, covariance cache 0.13 GB while loading,
features 0.07 GB per band choice. About 5-10 minutes for all 27 fits (3 variants x 9 units).

## Commands

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
# 1. timing run, one fold
.venv\Scripts\python.exe scripts/run_nb106_time_domain_branch.py --only S0
# 2. all units (S0 is skipped), then the score, precondition, gate and decision
.venv\Scripts\python.exe scripts/run_nb106_time_domain_branch.py
```

Outputs: `outputs/NB-106/<variant>/<unit>.npz` and `outputs/NB-106/results_nb106.csv`. Stdout ends with
the PRECONDITION, GATE and DECISION lines. `--score-only` rescores without fitting.
