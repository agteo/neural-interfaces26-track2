# NB-024 — causal-normalized global EEGNet

## Question

Can a global EEGNet improve robust streamed inference by adapting only its
input normalization to the current unlabeled session, while complying exactly
with the Track 2 submission contract?

## Fixed design

- Workflow: Track 2 Benchopt training/evaluation workflow on public PROTEUS,
  not the optimistic NeuralBench REVE preprocessing path.
- Base classifier: EEGNet trained globally on the supplied training split.
- Training preprocessing: independent channel-wise normalization of each
  labelled training window.
- Inference preprocessing: channel-wise running mean/variance updated from the
  current window and prior windows of the same session. The first 16 windows
  use a cumulative mean; later windows use an EMA with rate `1/16`.
- State: `reset_state()` clears all running statistics. The evaluator makes a
  fresh deep copy per participant-session stream.
- Inputs: the supplied `(1, 41, 480)` tensor only. No participant/session/run
  metadata, labels, future windows, whole-recording statistics, downloads, or
  writes during inference.
- Training recovery: a local full-state `training_state.pt` is written after
  each epoch; the upload needs only `submission.py` and `weights.pt`.

## Commands

```powershell
$env:TRACK2_DATA_DIR = "C:\Users\alext\Documents\BCI\data"
$env:NEURALBENCH_EXTRACT_CPUS = "1"
benchopt prepare tracks/bci_decoding --config tracks/bci_decoding/training.yml
benchopt run tracks/bci_decoding --config tracks/bci_decoding/training.yml -s CausalNormEEGNet
```

The run trains and exports a candidate submission folder under
`tracks/bci_decoding/outputs/CausalNormEEGNet/`. Do not upload it yet.

`TRACK2_DATA_DIR` keeps NeuralBench's cache path short on Windows and reuses
the existing public PROTEUS data. `NEURALBENCH_EXTRACT_CPUS=1` serializes
cache extraction, avoiding Windows concurrent-cache directory races. Keep both
variables set in every new PowerShell session used for this experiment.

## Promotion rule

First verify the exported inference model locally under the Track 2 stream
contract. Consider it for a warm-up submission only if it completes inside the
resource budget and improves the official cell-mean metric over the current
submission-ready baseline. Any improvement is evidence for causal adaptation,
not evidence that participant identity was inferred.

## Result

Completed under the public Track 2 streaming contract with
`balanced_accuracy_cell_mean = 0.3401844063` across 8 cells in `34.9455 s`.
Other diagnostics: session mean `0.3398655656`, pooled balanced accuracy
`0.3401797416`, and accuracy `0.3390728477`. The run exported
`submission.py` and `weights.pt` under
`tracks/bci_decoding/outputs/CausalNormEEGNet/`.

Do not promote it yet. Training uses per-window normalization while inference
also uses running session statistics; a paired stateless per-window-normalized
EEGNet control is required to isolate whether the causal state helps.
