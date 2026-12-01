# Neural Interfaces 2026 — Track 2

**Write-up:** [Three EEG decoding challenges: what worked and what didn't](https://alexteo.com/blog/eeg-decoding-challenges-2026.html) · [technical notes for all three tracks](https://alexteo.com/blog/eeg-decoding-challenges-2026-annex.html)

## About this repository

My entry for Track 2 (BCI decoding) of the
[Neural Interfaces 2026 challenge](https://neural-interfaces26.github.io/), part of the Brain and
Body Workshop at NeurIPS 2026. From 4 seconds of 41-channel EEG (the PROTEUS dataset), the
model has to tell which of three mental tasks someone is doing: imagining a hand movement,
doing subtraction, or thinking of words. Half the sealed test is new sessions from known
people, and half is new people.

**Result:** sealed balanced accuracy of 0.775 (chance is 0.333). The organisers' baselines
scored 0.493 (EEGNet) and 0.588 (SincShallowNet), and the leaders were around 0.85.

**Start here:**

- [`docs/15-track2-final-retrospective.md`](docs/15-track2-final-retrospective.md): the final model,
  what worked and what didn't.
- [`docs/00-experiment-results-index.md`](docs/00-experiment-results-index.md): every experiment and
  its result.
- [`experiments/ledger.csv`](experiments/ledger.csv): one row per run.

**How this was done:** on one home PC with an Nvidia RTX 4060 Ti (16 GB), alongside a
Mac for analysis. I used Claude and ChatGPT agents as research assistants: they helped
write the experiment and training scripts and keep these notes. Where the notes mention
a "review" or "review pass", that was an AI model checking the evidence and suggesting
next steps. "I" in the notes is me; "we" is me working with those assistants.

No datasets, checkpoints or submission files are included. The datasets keep their own
licences, so download them from the original sources.

## Workspace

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

## First run (NB-001)

The first public PROTEUS EEGNet run completed with streamed balanced accuracy
of 0.29919. Its retained checkpoint is suitable for a first package/replay
test, but it was below the 33.3% constant-class reference. Later experiments
are in the results index above.

