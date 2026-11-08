# NB-088 — causal test-time entropy minimisation on the BatchNorm affine parameters

Status: completed 2026-11-08; combined gate FAILED (primary entdiv lr 1e-3: LOSO -0.0032 4/8, known -0.0211 0/4). Monotone in lr; closed.

## Motivation

The top sealed entry runs 2.4x longer than NB-084 per evaluation (1022 s vs
429 s), which is consistent with per-window gradient-based test-time adaptation
or a heavier backbone. The only mechanisms that have helped us are label-free
within-session adaptations of low capacity: causal AdaBN (NB-083, statistics)
and causal prior equalisation (NB-086, a 3-vector bias). TENT-style entropy
minimisation on the BatchNorm affine parameters is the next step up: a few
hundred parameters per net, label-free, contract-legal (current and earlier
windows of the session only, reset per stream). NB-078 is not a precedent: it
fed hard pseudo-labels into the covariance head.

## Method (inference-only)

For each of the six BatchNorm families of hybrid H (sh, sha, shB, shBa, fb,
fba; three seeds each), per stream, with the affine parameters reset to the
trained values at every stream boundary: for each window in acquisition order,
one forward pass with causal AdaBN statistics (n0 = 30, current plus earlier
windows, treated as constants), the prediction is recorded *before* the
update, then one Adam step on the BatchNorm weight and bias:

- `ent`: loss = entropy of the window's prediction;
- `entdiv`: loss = entropy minus the entropy of an exponential moving average
  (0.9) of the predicted probabilities, with gradient through the current
  window only. The diversity term targets the class collapse found in NB-085.

Learning rates 3e-4, 1e-3, 3e-3. The adapted nets replace the AdaBN nets in H
(0.40 covbal, 0.10 ms/msa, 0.50 nets; covbal, ms, msa from the saved NB-065 /
NB-072 / NB-079 probabilities), and the NB-086 prior equalisation (gamma 1,
n0 30) is applied after fusion, so every variant is scored exactly as the
NB-087 package would be.

Checkpoints: NB-083 LOSO parts (`outputs/NB-083/parts/subject_<h>_<key>.pt`)
and NB-079 global parts (`outputs/NB-079/parts/global_<key>.pt`). Nothing is
retrained.

## Pre-declared primary and gate

Primary variant: `entdiv`, learning rate 1e-3. Other variants are sensitivity.

Reference: the NB-087 configuration (H with AdaBN n0 = 30 plus equalisation),
from the saved NB-083 probabilities. Combined gate, paired per unit:
1. LOSO mean not more than 0.01 below the reference;
2. P04/P10 later sessions mean at least 0.02 above, with at least 3/4 up.

If a sensitivity variant looks clearly better than the primary, it needs a
fresh pre-declaration before promotion. Known risk, recorded before running:
single-window entropy minimisation can drift toward over-confident collapse;
if `ent` collapses and `entdiv` does not, that is the diversity term working,
not a reason to tune.

## Commands (PowerShell, from the repo root)

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
python scripts/run_nb088_causal_tta_entropy.py
```

Resumable: one npz per unit (`outputs/NB-088/probs_known.npz`,
`probs_subject_<h>.npz`), written atomically; re-running skips finished units.
Scoring only, after the npz files exist:

```powershell
python scripts/run_nb088_causal_tta_entropy.py --score-only
```

Rough cost: about 310k single-window forward/backward passes of small nets
(18 nets x 6 variants x about 2900 windows); on the RTX 4060 Ti expect well
under an hour. Memory is light (the raw cache plus one net at a time).

Outputs: `outputs/NB-088/results_nb088.csv` and the gate verdict on stdout.
