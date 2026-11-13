# NB-100 — per-run cue balance as a causal prior (urn forward filter)

Status: CLOSED 2026-11-13. FAILED (LOSO +0.0025, 5/8; known +0.0106, 3/4). Step b (true runs) +0.0067 / +0.0210: known clears the stop bar, LOSO does not; no boundary detector built (its ceiling is step b).

## Why

Every public session is 6 runs; runs 3 to 6 are exactly 10/10/10, runs 1 and 2 are nominally
12/12/12 and one is usually short (30 to 34 kept). Stream 13 (P10 s3) has 36-cue runs at positions
5 and 6. Order within a run is a random permutation. "Least-seen class so far in this run" from the
true history scores 0.459. NB-086 / NB-092 balanced over the whole stream only; a per-run
constraint is six times tighter and strongest at each run's end.

Layout checked read-only on 2026-11-12 (per stream: run lengths, class counts, one context per run):
matches the above for all 14 streams.

## Method

Exact causal forward filter over drawn counts `d = (d0, d1, d2)` within a run (urn of `n` per class,
without replacement): prior `P(k | d) = (n - d_k) / (3n - t)`, likelihood `l_t = p_t ** (1/tau)`,
output `q_t ∝ Σ_d α(d) P(k | d) l_t(k)`, update with the same weights (own posterior) or the true label
(ceiling). Uniform prior once the urn is exhausted or the stream runs past the schedule. Resets per
segment and per stream. Uses only windows up to t and a window counter.

Urn size: `n = 12` for runs 1 and 2 (and any run longer than 30), `n = 10` otherwise. This is a
small change from the handover ("n = 10 for 30-cue runs"): stream 12's run 1 kept 30 cues with counts
11/10/9, which an n = 10 urn cannot hold, so `n` is set from the run's position, not its kept length.

| Variant | History | Boundaries | Base | tau |
|---|---|---|---|---|
| `a_true_t1` | true labels | true | NB-087 | 1 | ceiling, not deployable |
| `b_true_t{0.5,1,2}` | own posterior | true | NB-087 | 0.5/1/2 |
| **`c_nom_t1` (PRIMARY)** | own posterior | nominal 36,36,30,30,30,30 | NB-087 | 1 |
| `c_nom_t{0.5,2}` | own posterior | nominal | NB-087 | 0.5/2 |
| `c_shift-3_t1`, `c_shift-6_t1` | own posterior | first run 33 / 30, rest as nominal | NB-087 | 1 |
| `c_nom_s13true_t1` | own posterior | nominal, but stream 13 true | NB-087 | 1 | cost of stream 13 breaking the layout |
| `b_true_t1_baseH`, `c_nom_t1_baseH` | own posterior | true / nominal | H (no equalisation) | 1 |

Stream 13 is in both fold S9 and the known unit P10 s3, so the primary already pays for its broken
layout; `c_nom_s13true_t1` shows how much.

Smoke tests built into the script (run before scoring, abort on failure): n = 1e9 returns the base
probabilities to 1e-6; changing windows after t leaves outputs up to t bit-identical; true history
on a balanced 30-cue run gives probability 1 to the last cue; first-window prior is uniform.

## Stop rule (pre-declared)

Step b (`b_true_t1`) is the decision point. If it is below +0.015 LOSO **and** below +0.02 known,
close NB-100 and do not refine step c. If step b clears it but step c fails, record and propose (not
build) a run-boundary detector.

## Gate (paired per unit, reference NB-087 = `equalise(H, gamma 1, n0 30, raw)`; pass if either)

- A: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
- B: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.

Applied to `c_nom_t1` only. Other variants are sensitivity and cannot be promoted.

## Compliance and risk

Organisers' FAQ ("Streaming and adaptation"): run / interface metadata are not passed to the model;
causal label-free adaptation on the current and earlier windows of a session is allowed. NB-100 uses
its own earlier outputs and a window counter, reset per session. The user confirmed on 2026-11-12
that a rule-compliant method may proceed. Practical risk: sealed sessions may not follow the public
run layout (stream 13 already does not); see the shift and stream-13 rows.

## Cost

Saved outputs only (NB-083 / 065 / 072 / 079 via `units()`), CPU, under a minute, < 1 GB RAM.

## Command

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
.venv\Scripts\python.exe scripts/run_nb100_run_urn_prior.py
```

Output: `tracks/bci_decoding/outputs/NB-100/results_nb100.csv`; stdout gives per-unit tables,
deltas / SE / folds up, the stop rule and the gate.
