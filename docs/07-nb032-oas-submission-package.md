# NB-032 OAS single-model submission package

## Candidate

The package uses NB-032 / `FilterBankOASLogCovSeed48`, the strongest individual
OAS seed. It reached public cell-mean balanced accuracy `0.4524543088`. The
three-seed OAS family mean was `0.4389772394` with sample standard deviation
`0.0119125433`, exceeding the original FilterBankLogCov family mean by
`0.0172083887`.

## Archive

- Archive: `submissions/NB-032-oas-logcov.zip`
- SHA-256: `DD90CF2D8441024B5CF040339C5BB571134AB8B8BB24647D3424A36673422D38`
- Root entries: `submission.py`, `weights.pt`
- Weight SHA-256: `08EC3184B62972D60C3A0802E9816A77EC35F5D3EC27BADB533F4D565FF4BB77`

The staged `weights.pt` was copied directly from
`tracks/bci_decoding/outputs/FilterBankOASLogCovSeed48/weights.pt`; source and
packaged hashes match. The resumability-only `training_state.pt` is excluded.

## Contract review

The self-contained `submission.py` defines `Solver(CompetSolver)` and the OAS
filter-bank log-covariance architecture. It loads only packaged weights and
uses only `torch` plus worker-provided `benchmark_utils`. Each prediction uses
only its current EEG window: no metadata, mutable state, test-time fitting,
downloads, or writes occur.

## Final local replay command

Run this yourself before upload. **Correction (2026-11-01):** the command below
uses `training.yml`, which selects `training=True`; it retrains and rewrites the
staging folder rather than replaying it. For an inference-only replay use
`benchopt run tracks/bci_decoding -d "BCI[study=dreyer2026proteus]" -s <folder>\submission.py`
(see `docs/08`). Original text:

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
$env:NEURALBENCH_EXTRACT_CPUS = "1"
$env:COMPET_SUBMISSION_DIR = "$PWD\submissions\NB-032-oas-logcov"
benchopt run tracks/bci_decoding --config tracks/bci_decoding/training.yml -s "$PWD\submissions\NB-032-oas-logcov\submission.py"
```

If it completes, upload the ZIP unchanged. Do not ZIP the enclosing folder or
add `README.md` or `training_state.pt`.

## Staging-folder status (2026-11-01)

The uploaded `submissions/NB-032-oas-logcov.zip` (SHA-256 `DD90CF2D...`) is
the correct NB-032 package, but the extracted staging folder
`submissions/NB-032-oas-logcov/` has since been overwritten by the NB-033
training run (temporal solver, non-self-contained `submission.py`, different
`weights.pt`). Do not re-zip from it. To rebuild NB-032, copy `weights.pt` from
`tracks/bci_decoding/outputs/FilterBankOASLogCovSeed48/` into a fresh folder
with the original `submission.py` from the ZIP.
