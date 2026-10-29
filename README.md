# Neural Interfaces 2026 — Track 2

Personal research workspace for the BCI Decoding track of the EEG/EMG
Foundation Challenge 2026.

This repository contains only our research records, Windows launch helpers,
environment pins, and future submission provenance. It deliberately does not
vendor the organizer's competition repository, datasets, NeuralBench caches,
checkpoints, or virtual environment.

## Start here

- [`docs/00-experiment-results-index.md`](docs/00-experiment-results-index.md)
  — completed runs and their interpretation.
- [`experiments/direction.md`](experiments/direction.md) — research strategy.
- [`experiments/plan.md`](experiments/plan.md) — repeatable execution steps.
- [`experiments/ledger.csv`](experiments/ledger.csv) — compact run ledger.

## Local setup

Create and activate the Python 3.12 environment with `uv`, then install the
pinned research stack:

```powershell
uv python install 3.12
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install --reinstall -r requirements\core.txt
```

Use `scripts/neuralbench_windows.py` rather than the raw `neuralbench` command
on native Windows. It applies the small compatibility shims needed by the
current NeuralBench/Exca stack.

## Organizer competition kit

Clone the official kit beside this workspace when you need submission templates
or local Benchopt validation:

```powershell
git clone https://github.com/neural-interfaces26/2026-competition.git competition-kit
```

`competition-kit/` is intentionally ignored. Record the upstream commit in an
experiment record whenever it affects a result or submission.

## NB-001 status

The first public PROTEUS EEGNet run completed with streamed balanced accuracy
of 0.29919. Its retained checkpoint is suitable for a first package/replay
test, but it is below the 33.3% constant-class reference and is not yet a
competitive model.

