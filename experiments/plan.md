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
the 33.3% constant-class reference, but so is the organizer's 32.6% public
EEGNet reference. The preliminary submission was accepted. Continue with the
fixed seed series before diagnosing or changing this baseline.

**Exit criterion:** the checkpoint exists and the complete baseline record is
filled in. A seed-33 score alone is not a model-selection result.

## Phase 2 — baseline replication

Completed: seed 34 (`0.28905`) and seed 35 (`0.35608`) used the same protocol
as NB-001. The seed-33/34/35 mean is `0.31477` with sample SD `0.03613` for
`test/bal_acc_stream_mean`. The variance makes single-run architecture claims
unsafe, but the frozen EEGNet baseline is now sufficient for controlled
comparison.

## Phase 3 — controlled research

NB-004's CTNet seed-33 screen scored `0.34905` under the identical data,
split, budget, and checkpoint policy. It is above the EEGNet series mean, so
the next controlled experiments are matched CTNet seeds 34 and 35. Avoid a
broad hyperparameter search against the public proxy.

## Competition path

NeuralBench develops the model; Benchopt/Codabench validates the submission
contract. Once a checkpoint is worth packaging, use the Track 2 bridge and
local Benchopt workflow in `tracks/bci_decoding/README.md`. Do not package or
upload a debug-only checkpoint.

