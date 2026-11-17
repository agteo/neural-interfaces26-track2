# NB-111 — similarity-weighted refit of the order-3 delay head

Status: CLOSED 2026-11-17, FAILED at stage 1. Known member vs NB-104 swap3 +0.0013 (1/4; bar +0.01, 3/4); branch alone +0.0078 (3/4); own subject top-weighted 2/4 (P10 yes, P04 picked subject 5). Run by Claude at the user's request.

## Why

The remaining loss is subject-specific class collapse (NB-085). Half the sealed test is later sessions
of participants whose first session is in the final fit. Every head so far weights training subjects
equally. Re-centring removes each session's mean from the features, but the raw (not re-centred)
log-covariance mean still identifies the subject. NB-111 uses that mean to up-weight the training
subjects that look like the incoming session, then refits the delay head.

- **Known participants:** this should pick out their own earlier session, a soft version of NB-079's
  specialists, which failed as hard ones.
- **Unseen subjects:** it picks out their nearest neighbours.

No earlier experiment weighted subjects by similarity. Evidence against: NB-039a found that more
subjects help, pooling beat selection there, and the weights here never fall below half of uniform. My
estimate is about 5% to pass the gate.

## Method (`scripts/run_nb111_similarity_weighted_delay.py`)

Per held stream, in acquisition order. The head used from window T is fitted with windows before T
only.

1. `m_T`: the mean matrix log (7 x 123 x 123, not re-centred) of the stream's first T windows.
2. `d2_k = ||m_T - M_k||^2`, where `M_k` is training subject k's mean matrix log.
3. `sim_k = exp(-(d2_k - min d2) / tau)`, with `tau` the median pairwise `d2` between training
   subjects.
4. `w_k = 0.5 + 0.5 sim_k / mean(sim)`.
5. Refit the NB-104 head (warm start, C 1e-3) on all training windows with weights
   `group_weights * w_k`, at T = 30, 60, 100 and 150. Windows before 30 use the plain NB-104 head.

NB-104's features, re-centring and standardiser are unchanged. The script checks that its plain head
reproduces NB-104's saved probabilities (max |dp| < 1e-4).

## Pre-declared

Reference: **the candidate, NB-104 swap3** (`0.4 delay3 + 0.1 ms + 0.5 nets`, packaged as NB-110).
NB-103 is printed for comparison.

- **Primary:** `equalise(0.4 sim3 + 0.1 ms + 0.5 nets)`, gamma 1, n0 30.
- **Stage 1** (`--only known`, run first). Continue only if both hold:
  - the known member vs swap3 gains at least +0.01 with at least 3/4 up;
  - the participant's own subject gets the largest weight at the last refit in at least 3 of the 4
    streams (mechanism check).

  Otherwise NB-111 fails and is closed, with no variants.
- **Gate:** on all units, member vs swap3, A or B.
- **Confirmation:** a pass must repeat at C 3e-4 before any packaging decision. A package would need
  the per-subject mean logs and all training features in the ZIP (about 1 GB), plus timing for the
  refits within the 60-minute limit. That is a real packaging cost, to be judged only if it passes.

## Cost

CPU, 4 threads. About 6 GB RAM peak on the known unit. About 5-10 min for the known unit and 25-35 min
for all units.

## Commands

Check free RAM (at least 7 GB).

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
# 1. stage 1
.venv\Scripts\python.exe scripts/run_nb111_similarity_weighted_delay.py --only known
# 2. only if the STAGE 1 line says CONTINUE
.venv\Scripts\python.exe scripts/run_nb111_similarity_weighted_delay.py
# 3. only if DECISION [main] says PASS
.venv\Scripts\python.exe scripts/run_nb111_similarity_weighted_delay.py --C 3e-4
```

Outputs: `outputs/NB-111/<arm>/<unit>.npz` and `outputs/NB-111/results_<arm>.csv`.
