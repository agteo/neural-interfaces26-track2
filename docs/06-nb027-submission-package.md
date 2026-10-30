# NB-027 single-model submission package

## Candidate

The package uses NB-027 / `FilterBankLogCovSeed43`, the strongest member of
the three unchanged seeds. Its public Track 2 cell-mean balanced accuracy was
`0.4307397880`; the predeclared three-seed family mean was `0.4217688507` with
sample standard deviation `0.0079199391`.

## Archive

- Archive: `submissions/NB-027-filterbank-logcov.zip`
- SHA-256: `4510032B8F83C2E0C40C18601857419635C6B6F7B773F7ABECAEC6417BA430F8`
- Root entries: `submission.py`, `weights.pt`
- Weight SHA-256: `FE90CC9E6DF34D87F2EEEE191DA8E02574D4C5F6856B510DBD647FE149B8E18E`

`weights.pt` was copied directly from
`tracks/bci_decoding/outputs/FilterBankLogCovSeed43/weights.pt`; its source
and packaged hashes match. The resumability-only `training_state.pt` is
intentionally excluded.

## Contract review

The self-contained `submission.py` defines `Solver(CompetSolver)` and embeds
the fixed filter-bank log-covariance architecture. It loads only the packaged
weights and depends only on `torch` plus the competition worker's
`benchmark_utils`. Inference has no metadata access, downloads, writes,
test-time fitting, or mutable cross-window state.

## Final local replay command

Run this yourself before uploading; it validates the exact staging folder
against the public Track 2 workflow without starting a training run:

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
$env:NEURALBENCH_EXTRACT_CPUS = "1"
$env:COMPET_SUBMISSION_DIR = "$PWD\submissions\NB-027-filterbank-logcov"
benchopt run tracks/bci_decoding --config tracks/bci_decoding/training.yml -s "$PWD\submissions\NB-027-filterbank-logcov\submission.py"
```

If it finishes, upload the ZIP as-is. Do not ZIP the enclosing directory or
add the local `README.md` and training-state file.

## Warm-up upload outcome

The submitted NB-027 package reported approximately `0.43` balanced accuracy
cell mean, matching its local public validation (`0.4307397880`) to the
reported precision. This confirms the ZIP ingestion and self-contained
inference wrapper work on Codabench. It is warm-up feedback, not a sealed
generalization estimate; do not tune repeatedly against it.
