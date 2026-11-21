# NB-151 to NB-153 — final-day spare-slot variants of NB-148

Status: CLOSED 2026-11-21. NB-151 ran (about 35 s); no variant passed the spare-slot bar, so NB-152 / NB-153 were not run.
Earlier: READY 2026-11-21 (scripts written on the Mac, not yet run; caches, checkpoints and packages are on the GPU
machine). Organisers opened extra sealed slots; the deadline is still 2026-11-21 23:59 CET.

## Why

NB-148 (cold-start priors 10) is the best sealed score, 0.756. With free slots and best-score ranking, a submission
only has to be not expected to be worse. Two inference-side candidates have dev evidence but were never scored in
the NB-148 configuration:

1. **delay3 prior n0 5** (nets and alignment stay 10). NB-143: delay3 alone on shuffled streams n0 10 +0.013 /
   +0.023, n0 5 +0.016 / +0.036. The 30 -> 10 step is the only change that transferred to sealed as predicted
   (+0.003). NB-144 scored n0 5 only jointly with nets n0 5 ('all-5' +0.0013 / +0.0118).
2. **Second net set**: average the 18 NB-093 session-BatchNorm nets with the existing nets (36 nets). NB-094:
   +0.0029 / +0.0039 in the old chronological NB-087 configuration. Seed averaging reduces variance, so it is the
   change least likely to hurt.

Expected sealed effect of either: +0.001 to +0.005 (dev gains have transferred at about 1/6, NB-116).
Not a route toward the ~0.84 leaders (see the 2026-11-21 Fable review in `experiments/direction.md`).

## Runs

| ID | Script | Where | Time | What |
|---|---|---|---|---|
| NB-151 | `scripts/run_nb151_final_day_variants.py` | GPU (inference) | ~5 min | NB-093 nets at n0 10 on the NB-142 shuffle; scores REF / d3 5 / 36 nets / both |
| NB-152 | `scripts/run_nb152_final_fit_session_bn_nets.py` | GPU (training) | ~10-20 min | final fit of 18 session-BN nets on all 2,655 windows (NB-093 recipe, new seeds) |
| NB-153 | `scripts/run_nb153_build_package.py` | CPU | <1 min, or 10-20 min with the d3 refit | builds `submissions/NB-153-d3n0{5,10}-{one,two}set/` + ZIP |
| NB-153 verify | `scripts/verify_nb153_package.py` | CPU or GPU | a few min | parity, causality, timing, in-sample replay |

## Pre-declared spare-slot bar (NB-151, vs the NB-148 configuration, shuffled streams)

Build and submit a variant only if mean LOSO >= -0.002 AND mean known >= -0.002 AND LOSO + known >= +0.006.
Variants: V1 d3 n0 5; V2 36 nets; V3 both. If several pass, submit in the order V3, V2, V1, but only V3 if one slot.

## Runbook (PowerShell, repo root, GPU machine)

```powershell
git pull
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"

# 1. GPU: start the long pole first (it does not depend on the dev result)
.venv\Scripts\python.exe scripts/run_nb152_final_fit_session_bn_nets.py *> tracks/bci_decoding/outputs/NB-152.log

# 2. GPU, small; can run alongside step 1
.venv\Scripts\python.exe scripts/run_nb151_final_day_variants.py *> tracks/bci_decoding/outputs/NB-151.log

# 3. CPU, alongside 1-2: the d3 n0 5 one-set package (only submitted if V1 passes)
.venv\Scripts\python.exe scripts/run_nb153_build_package.py --d3-n0 5 *> tracks/bci_decoding/outputs/NB-153-d3n05-oneset.log

# 4. After 1 and 2: the two-set package, d3 n0 5 if V3 passes, else 10 if V2 passes
.venv\Scripts\python.exe scripts/run_nb153_build_package.py --d3-n0 5 --two-set *> tracks/bci_decoding/outputs/NB-153-d3n05-twoset.log

# 5. Verify and replay every package you might submit
.venv\Scripts\python.exe scripts/verify_nb153_package.py --package submissions/NB-153-d3n05-twoset
.venv\Scripts\python.exe scripts/replay_official_stream.py --package submissions/NB-153-d3n05-twoset
```

## Acceptance checks before upload

- verify: constants as intended; fused == 0.5 (A + B) max |diff| 0 (two-set) or N0-patched parity 0 (one-set);
  predict == offline equalise; output type matches NB-148; batch == one-window; deepcopy / reset pass;
  sealed timing estimate below 3600 s (two-set computes the cov branch twice: expect about 1,200-1,300 s).
- official replay runs cleanly and scores about 1.0 in-sample, as NB-148.
- ZIP root lists `submission.py`, `weights.pt` (and `set_b/weights.pt` for two-set).

## Risks

- `submission.py` was not visible when the wrapper was written (packages are gitignored). The builder fails loudly
  if NB-148's file does not have exactly one indented `N0 = 10`, and the verify script checks the wrapper against
  two independent loads. If the base `Solver.load_model` ignores `meta["submission_dir"]` the set-B load will
  either fail or equal set A; the "set B alone vs A alone: argmax differs" check catches the second case.
- The two-set package reads a subdirectory (`set_b/`) of the read-only submission directory. Reading is allowed;
  the official replay exercises it.

## Result (NB-151, 2026-11-21)

| Variant | LOSO vs NB-148 config | known vs NB-148 config | Bar |
|---|---|---|---|
| V1 d3 n0 5 | +0.0033 (SE 0.0010, 5/8) | -0.0030 (SE 0.0017, 0/4) | skip |
| V2 36 nets | +0.0034 (SE 0.0028, 5/8) | -0.0054 (SE 0.0064, 1/4) | skip |
| V3 both | +0.0021 (SE 0.0035, 5/8) | -0.0028 (SE 0.0087, 2/4) | skip |

The NB-093 nets are better alone (+0.005 LOSO, +0.015 known over NB-083 nets) but do not add to the fusion on
known sessions. All gains are inside fold noise. NB-148 stays the final submission.
