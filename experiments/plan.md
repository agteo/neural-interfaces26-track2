# Track 2 execution plan

## Phase 0 — environment and cache readiness

Completed: Python 3.12 `uv` environment, CUDA-capable PyTorch, PROTEUS
download/cache preparation, and the Windows NeuralBench debug smoke test.

The Windows environment must use the pinned compatibility set:

```powershell
uv pip install --reinstall -r requirements\core.txt
```

Verify CUDA before a training run:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## Phase 1 — public EEGNet baseline (run tomorrow)

From the project root with `(.venv)` active:

```powershell
python scripts\run_nb001_eegnet.py
```

The launcher intentionally differs from the generic CLI:

- forces in-process execution for Windows compatibility;
- uses `num_workers=0`, the stable low-RAM profile from Track 1;
- retains `best.ckpt` rather than deleting it at exit; and
- writes a resolved config, environment snapshot, and compact run-folder
  reference under
  `SAVE_DIR\NB-001\<timestamp>\`.

Completed on 2026-10-29: `test/bal_acc_stream_mean = 0.29919`, selected
checkpoint retained, 78.0 seconds reported training time. The score is below
the 33.3% constant-class reference, so package this checkpoint once to verify
the competition path, then diagnose it before launching seed replications.

**Exit criterion:** the checkpoint exists and the complete baseline record is
filled in. A seed-33 score alone is not a model-selection result.

## Phase 2 — baseline replication

Create exact copies of the NB-001 launcher for seeds 34 and 35 only after a
seed-33 candidate reaches at least the constant-class reference. Change only
seed identifiers and output/ledger IDs. Report the three-seed mean and sample
standard deviation of `test/bal_acc_stream_mean`.

## Phase 3 — controlled research

Run one predeclared change against the frozen baseline. Promote it only after
the matched three-seed comparison is favourable. Start with CTNet or an
explicitly documented within-session adaptation hypothesis; avoid a broad
hyperparameter search against the public proxy.

## Competition path

NeuralBench develops the model; Benchopt/Codabench validates the submission
contract. Once a checkpoint is worth packaging, use the Track 2 bridge and
local Benchopt workflow in `tracks/bci_decoding/README.md`. Do not package or
upload a debug-only checkpoint.

