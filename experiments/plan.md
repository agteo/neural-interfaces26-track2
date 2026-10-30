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

Completed: CTNet scored `0.34905`, `0.36059`, and `0.35474` at seeds 33, 34,
and 35, respectively. Its mean is `0.35479` with sample SD `0.00577`, compared
with EEGNet's `0.31477 ± 0.03613`; CTNet is now the public baseline. Avoid a
broad hyperparameter search against the public proxy.

## Phase 4 — approved distillation branch

The CTNet seed-series gate was met. The CTNet-to-EEGNet seed-33 distillation pilot
using frozen teacher logits from training windows only. The student must use
the unmodified streamed submission interface and cannot depend on the teacher
at inference. This branch targets generalization and compact deployment, not
faster training. Its complete protocol and leakage safeguards are in
`experiments/configs/NB-007-distillation.md`.

NB-007 scored `0.29878`, below matched EEGNet seed 33 (`0.29919`). The
subsequent no-KD control and cached/ensemble/feature variants (NB-008--NB-012)
did not reverse that result: the best ensemble-teacher score was `0.28499`.
The distillation branch is closed. CTNet remains the public baseline; next,
evaluate a direct three-checkpoint CTNet logit ensemble before considering a
new CTNet-only ablation.

## Competition path

NeuralBench develops the model; Benchopt/Codabench validates the submission
contract. Once a checkpoint is worth packaging, use the Track 2 bridge and
local Benchopt workflow in `tracks/bci_decoding/README.md`. Do not package or
upload a debug-only checkpoint.

