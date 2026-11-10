# NB-094 — ensemble NB-083 and NB-093 nets (36 nets)

Status: CLOSED 2026-11-10. Gates FAILED: LOSO +0.0029 (5/8), known +0.0039 (1/4). Within noise; no final fit.

## Why

NB-093's session-BN nets scored level with NB-083's in the NB-087 configuration (LOSO -0.002, known
-0.001), so they form a second, independently trained set of the six BatchNorm families x 3 seeds.
Averaging two independent sets reduces seed/training variance.

## Method (inference-only, CPU, about a minute)

Net part of hybrid H = mean of the NB-083 and NB-093 AdaBN-n0-30 net averages; otherwise exactly the
NB-087 configuration (0.40 covbal + 0.10 ms/msa + 0.50 nets; prior equalisation gamma 1, n0 30).
Reference: NB-087 configuration from the NB-083 nets.

## Pre-declared gate (paired per unit; pass if either holds)

- A: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
- B: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.

## Command

```powershell
.venv\Scripts\python.exe scripts/run_nb094_two_set_net_ensemble.py
```

## If it passes

Final fit of the 18 session-BN nets on all public data; package 36 nets with NB-087's inference
(about 600 s estimated); verify and replay as NB-087.
