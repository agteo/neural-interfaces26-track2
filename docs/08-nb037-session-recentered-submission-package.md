# NB-037 session-recentered OAS single-model submission package

## Candidate

`SessionRecenteredOASLogCov` (NB-037): the NB-036 primary `ai_causal_n30` as a
self-contained, inference-only solver. Official local cell-mean balanced
accuracy `0.515352` (session mean `0.514627`, accuracy `0.513907`, 8 cells),
against NB-032's `0.452454`. Design and acceptance rule:
`experiments/configs/NB-037-session-recentered-solver.md`.

## Archive

- Archive: `submissions/NB-037-session-recentered.zip` (296,404 bytes)
- SHA-256: `B289B34265231BC230B1FE600245A036B1064F12F767C79EE43F4D2B96A43475`
- Root entries: `submission.py` (6,214 bytes), `weights.pt` (366,533 bytes)
- Weight SHA-256: `7153195B63A97853B3914FCE54E2D05F911EC67298EAD48533B8A51A8251572B`

`weights.pt` was copied from
`tracks/bci_decoding/outputs/SessionRecenteredOASLogCov/weights.pt`; source and
packaged hashes match. `submission.py` is the solver's model class verbatim
(only a comment differs) with training code, `numpy`, `sklearn` and the
`sys.path` edit removed.

## Local replay (done 2026-11-01)

Inference-only replay of the staging folder against the public PROTEUS stream
(`training=False`, run `benchopt_run_2026-11-01_14h59m07`):

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
$env:NEURALBENCH_EXTRACT_CPUS = "1"
$env:COMPET_SUBMISSION_DIR = "$PWD\submissions\NB-037-session-recentered"
benchopt run tracks/bci_decoding -d "BCI[study=dreyer2026proteus]" -s "$PWD\submissions\NB-037-session-recentered\submission.py"
Remove-Item Env:COMPET_SUBMISSION_DIR
```

Result: `balanced_accuracy_cell_mean = 0.515352`, session mean `0.514627`, accuracy
`0.513907`, identical to the training run. The cleaned `submission.py` therefore
reproduces the trained model exactly. The folder and ZIP contain no
`training_state.pt`.

Do **not** use `tracks/bci_decoding/training.yml` for a replay: it selects
`training=True`, retrains, and rewrites the submission folder.

## Contract review

`predict(X)` reads only the EEG window. The adaptation state is the running sum
of band log-covariances and a window count, held on the model copy, updated from
the current and earlier windows of the same session, and cleared by
`reset_state()`. No labels, metadata, downloads or writes. Unit tests
(`tracks/bci_decoding/test_recentered_oas.py`) passed: causality, reset and
deepcopy isolation, agreement with the NB-036 formula, state absent from the
weights.

## Open items

- Warm-up submission not yet made. Treat its score as integration confirmation,
  not a tuning signal.
- Public data is class-balanced within sessions; re-centering assumes that.
  Sealed-set behaviour is unmeasured.
