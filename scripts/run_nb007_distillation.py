"""Run leakage-safe seed-33 CTNet-to-EEGNet distillation on Windows."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as functional

from neuralbench_windows import install_windows_resource_shim


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "NB-007"
SEED = 33
TEMPERATURE = 2.0
DISTILLATION_WEIGHT = 0.5


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a checkpoint."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_teacher_checkpoint() -> Path:
    """Find the uniquely retained CTNet seed-33 checkpoint from NB-004."""
    candidates = list(
        (PROJECT_ROOT.parent / "r" / "NB004").rglob("best.ckpt")
    )
    if len(candidates) != 1:
        raise RuntimeError(
            "Expected exactly one NB-004 best.ckpt; pass --teacher-checkpoint "
            "explicitly if the cache contains multiple candidates."
        )
    return candidates[0]


def default_ensemble_checkpoints() -> list[Path]:
    """Return the retained CTNet checkpoints for seeds 33, 34, and 35."""
    checkpoints = []
    for experiment in ("NB004", "NB005", "NB006"):
        candidates = list((PROJECT_ROOT.parent / "r" / experiment).rglob("best.ckpt"))
        if len(candidates) != 1:
            raise RuntimeError(f"Expected exactly one {experiment} best.ckpt")
        checkpoints.append(candidates[0])
    return checkpoints


def target_indices(batch) -> torch.Tensor:
    """Convert this classification task's one-hot labels to class indices."""
    target = batch.data["target"]
    if target.ndim != 2:
        raise ValueError(
            f"Expected one-hot targets, got {tuple(target.shape)}"
        )
    return target.argmax(dim=1)


def segment_key(segment) -> tuple[str, float, float, str]:
    """Create a stable key for a cached training window."""
    return (
        str(segment.timeline),
        float(segment.start),
        float(segment.duration),
        repr(segment.trigger),
    )


class PenultimateFeatureHook:
    """Capture the input to a model's final learned layer."""

    def __init__(self, model: torch.nn.Module) -> None:
        learned = [
            module
            for module in model.modules()
            if isinstance(
                module,
                (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d),
            )
        ]
        if not learned:
            raise RuntimeError("Could not find a learned layer for feature matching")
        self.value: torch.Tensor | None = None
        self.handle = learned[-1].register_forward_pre_hook(self._capture)

    def _capture(self, _module, inputs) -> None:
        self.value = inputs[0]


def main(
    experiment_id: str = EXPERIMENT_ID,
    kd_weight: float = DISTILLATION_WEIGHT,
    temperature: float = TEMPERATURE,
    cache_teacher_logits: bool = False,
    teacher_checkpoints: list[Path] | None = None,
    feature_weight: float = 0.0,
    description: str | None = __doc__,
) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--teacher-checkpoint",
        type=Path,
        default=None,
        help=(
            "NB-004 CTNet best.ckpt; defaults to the unique retained "
            "checkpoint"
        ),
    )
    parser.add_argument(
        "--retry",
        action="store_true",
        help="Retry an interrupted run and resume full-state last.ckpt",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start from epoch zero even if last.ckpt exists",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Build data, teacher, and student without starting training",
    )
    args = parser.parse_args()
    if args.teacher_checkpoint is not None:
        resolved_teacher_checkpoints = [args.teacher_checkpoint.resolve()]
    elif teacher_checkpoints is not None:
        resolved_teacher_checkpoints = [path.resolve() for path in teacher_checkpoints]
    else:
        resolved_teacher_checkpoints = [default_teacher_checkpoint()]
    for checkpoint in resolved_teacher_checkpoints:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

    install_windows_resource_shim()

    from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
    from neuralbench.experiment_config import (
        apply_cluster,
        build_experiment_configs,
    )
    from neuralbench.main import Experiment

    from neuralbench.pl_module import BrainModule

    class DistillationModule(BrainModule):
        """Train the EEGNet student from labels and frozen CTNet logits."""

        def __init__(
            self,
            *module_args,
            teacher_models,
            teacher_feature_hooks,
            sample_batch,
            **module_kwargs,
        ) -> None:
            super().__init__(*module_args, **module_kwargs)
            self.teacher_models = torch.nn.ModuleList(teacher_models)
            self.teacher_feature_hooks = teacher_feature_hooks
            for parameter in self.teacher_models.parameters():
                parameter.requires_grad_(False)
            self.teacher_models.eval()
            self.student_feature_hook: PenultimateFeatureHook | None = None
            self.feature_projector: torch.nn.Linear | None = None
            if feature_weight > 0.0:
                assert sample_batch is not None and teacher_feature_hooks
                self.student_feature_hook = PenultimateFeatureHook(self.model)
                with torch.no_grad():
                    self.model_forward(sample_batch)
                if self.student_feature_hook.value is None:
                    raise RuntimeError("Student feature hook did not fire")
                teacher_size = teacher_feature_hooks[0].value.flatten(1).shape[1]
                student_size = self.student_feature_hook.value.flatten(1).shape[1]
                self.feature_projector = torch.nn.Linear(student_size, teacher_size)

        def _clear_student_feature(self) -> None:
            """Keep transient autograd activations out of streamed evaluation copies."""
            if self.student_feature_hook is not None:
                self.student_feature_hook.value = None

        def on_validation_start(self) -> None:
            # ResetPerStream deep-copies ``self.model`` on the first validation
            # batch. The pre-hook is attached to that model, so retaining the
            # last training activation here makes deepcopy reject its non-leaf
            # autograd tensor.
            self._clear_student_feature()

        def on_test_start(self) -> None:
            # The final held-out evaluation uses the same ResetPerStream path.
            self._clear_student_feature()

        def training_step(self, batch, batch_idx):
            labels = target_indices(batch)
            student_logits = self.model_forward(batch)
            hard_loss = self.loss(student_logits, labels)
            if kd_weight == 0.0:
                soft_loss = student_logits.sum() * 0.0
            elif teacher_logits_cache is not None:
                teacher_logits = torch.stack(
                    [teacher_logits_cache[segment_key(s)] for s in batch.segments]
                ).to(student_logits.device)
                soft_loss = functional.kl_div(
                    functional.log_softmax(student_logits / temperature, dim=1),
                    functional.softmax(teacher_logits / temperature, dim=1),
                    reduction="batchmean",
                ) * temperature**2
            else:
                self.teacher_models.eval()
                with torch.no_grad():
                    teacher_logits = torch.stack(
                        [model.model_forward(batch) for model in self.teacher_models]
                    ).mean(dim=0)
                soft_loss = functional.kl_div(
                    functional.log_softmax(student_logits / temperature, dim=1),
                    functional.softmax(teacher_logits / temperature, dim=1),
                    reduction="batchmean",
                ) * temperature**2
            total = (1.0 - kd_weight) * hard_loss + kd_weight * soft_loss
            feature_loss = student_logits.sum() * 0.0
            if feature_weight > 0.0:
                if teacher_logits_cache is not None:
                    self.teacher_models.eval()
                    with torch.no_grad():
                        _ = [model.model_forward(batch) for model in self.teacher_models]
                if (
                    self.student_feature_hook is None
                    or self.feature_projector is None
                    or self.student_feature_hook.value is None
                    or any(
                    hook.value is None for hook in self.teacher_feature_hooks
                    )
                ):
                    raise RuntimeError("Feature hook did not fire during training")
                teacher_feature = torch.stack(
                    [hook.value.flatten(1) for hook in self.teacher_feature_hooks]
                ).mean(dim=0)
                student_feature = self.feature_projector(
                    self.student_feature_hook.value.flatten(1)
                )
                feature_loss = functional.mse_loss(
                    functional.normalize(student_feature, dim=1),
                    functional.normalize(teacher_feature, dim=1),
                )
                total = total + feature_weight * feature_loss
            self.log("train/hard_loss", hard_loss, on_step=True, on_epoch=True)
            self.log("train/kd_loss", soft_loss, on_step=True, on_epoch=True)
            self.log("train/feature_loss", feature_loss, on_step=True, on_epoch=True)
            self.log("train/loss", total, on_step=True, on_epoch=True)
            return total

    def make_config(model: str, checkpoint: Path | None = None):
        configs = build_experiment_configs(
            "eeg", "_motor_imagery_stream", model=model, retry=args.retry
        )
        configs = [item for item in configs if item.get("seed") == SEED]
        if len(configs) != 1:
            raise RuntimeError(f"Expected one seed-{SEED} {model} config")
        config = configs[0]
        config["seed"] = SEED
        config["data.seed"] = SEED
        config["data.num_workers"] = 0
        config["wandb_config"] = None
        config["delete_checkpoints_on_exit"] = False
        if checkpoint is not None:
            config["pretrained_weights_fname"] = str(checkpoint)
        apply_cluster(config, None)
        return config

    student = make_config("eegnet")
    teachers = [
        make_config("ctnet", checkpoint)
        for checkpoint in resolved_teacher_checkpoints
    ]
    compact_dir = PROJECT_ROOT.parent / "r" / experiment_id.replace("-", "")
    compact_dir.mkdir(parents=True, exist_ok=True)
    student["infra.folder"] = str(compact_dir)
    for teacher in teachers:
        teacher["infra.folder"] = str(compact_dir)

    from neuralbench.config_manager import get_config

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record_dir = Path(get_config()["SAVE_DIR"]) / experiment_id / stamp
    record_dir.mkdir(parents=True, exist_ok=False)
    student.to_yaml(record_dir / "student-resolved-config.yaml")
    for index, teacher in enumerate(teachers):
        teacher.to_yaml(record_dir / f"teacher-{index}-resolved-config.yaml")
    (record_dir / "teacher.json").write_text(
        json.dumps(
            {
                "checkpoints": [str(path) for path in resolved_teacher_checkpoints],
                "sha256": [sha256(path) for path in resolved_teacher_checkpoints],
                "temperature": temperature,
                "distillation_weight": kd_weight,
                "cached_teacher_logits": cache_teacher_logits,
                "feature_weight": feature_weight,
                "training_rows_only": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # build_experiment_configs returns ConfDicts for BenchmarkAggregator to
    # coerce. This custom loop bypasses the aggregator, so instantiate here.
    student = Experiment.model_validate(student)
    teachers = [Experiment.model_validate(teacher) for teacher in teachers]

    loaders = student.data.prepare()
    for teacher in teachers:
        teacher.prepare_pl_module(loaders["train"], loaders["val"])
    student.prepare_pl_module(loaders["train"], loaders["val"])
    if student._brain_module is None or any(
        teacher._brain_module is None for teacher in teachers
    ):
        raise RuntimeError(
            "NeuralBench did not prepare the teacher or student module"
        )

    teacher_logits_cache: dict[tuple[str, float, float, str], torch.Tensor] | None = None
    if cache_teacher_logits and kd_weight > 0.0:
        teacher_logits_cache = {}
        cache_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        teacher_modules = [teacher._brain_module for teacher in teachers]
        assert all(module is not None for module in teacher_modules)
        teacher_modules = [module.to(cache_device).eval() for module in teacher_modules]
        cache_loader = loaders["train"].dataset.build_dataloader(
            batch_size=student.data.batch_size,
            shuffle=False,
            num_workers=0,
        )
        with torch.no_grad():
            for batch in cache_loader:
                logits = torch.stack(
                    [model.model_forward(batch.to(cache_device)) for model in teacher_modules]
                ).mean(dim=0)
                for segment, logit in zip(batch.segments, logits.cpu(), strict=True):
                    key = segment_key(segment)
                    if key in teacher_logits_cache:
                        raise RuntimeError(f"Duplicate teacher-cache key: {key}")
                    teacher_logits_cache[key] = logit
        if len(teacher_logits_cache) != len(loaders["train"].dataset):
            raise RuntimeError("Teacher-logit cache does not cover every training window")

    teacher_modules = [teacher._brain_module for teacher in teachers]
    assert all(module is not None for module in teacher_modules)
    teacher_modules = [module for module in teacher_modules if module is not None]
    teacher_feature_hooks: list[PenultimateFeatureHook] = []
    sample_batch = None
    if feature_weight > 0.0:
        teacher_feature_hooks = [
            PenultimateFeatureHook(module.model) for module in teacher_modules
        ]
        sample_batch = loaders["train"].dataset[0]
        teacher_device = next(teacher_modules[0].parameters()).device
        teacher_sample_batch = sample_batch.to(str(teacher_device))
        with torch.no_grad():
            for module in teacher_modules:
                module.model_forward(teacher_sample_batch)
        if any(hook.value is None for hook in teacher_feature_hooks):
            raise RuntimeError("Teacher feature hook did not fire")

    base = student._brain_module
    module = DistillationModule(
        model=base.model,
        loss=base.loss,
        metrics={
            key.removeprefix("val/"): value
            for key, value in base.metrics.items()
            if key.startswith("val/")
        },
        lightning_optimizer_config=base.lightning_optimizer_config,
        target_scaler=base.target_scaler,
        augmentation=base.augmentation,
        ch_names=base._ch_names,
        teacher_models=teacher_modules,
        teacher_feature_hooks=teacher_feature_hooks,
        sample_batch=sample_batch,
    )
    if args.preflight:
        report = {
            "status": "preflight-passed",
            "teacher_checkpoint": str(teacher_checkpoint),
            "student_parameters": sum(
                parameter.numel() for parameter in module.model.parameters()
            ),
            "teacher_parameters": sum(
                parameter.numel()
                for parameter in module.teacher_model.parameters()
            ),
            "temperature": temperature,
            "distillation_weight": kd_weight,
            "cached_teacher_logits": teacher_logits_cache is not None,
        }
        (record_dir / "preflight.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(json.dumps(report, indent=2), flush=True)
        return
    # NeuralBench adds LearningRateMonitor by default. This standalone runner
    # intentionally disables loggers, so retain the training callbacks except
    # that logger-dependent monitor.
    callbacks = [
        callback
        for callback in student.setup_trainer().callbacks
        if not isinstance(callback, LearningRateMonitor)
    ]
    callbacks.append(
        ModelCheckpoint(
            dirpath=student.infra.uid_folder(),
            save_last=True,
            save_top_k=0,
            save_weights_only=False,
            enable_version_counter=False,
        )
    )
    trainer = student.trainer_config.build(
        logger=False,
        callbacks=callbacks,
        accelerator="auto",
        devices=1,
        num_nodes=1,
    )
    resume_path = student.infra.uid_folder() / "last.ckpt"
    checkpoint_path = None
    if resume_path.exists() and not args.no_resume:
        checkpoint_path = str(resume_path)
        print(f"Resuming {experiment_id} from {resume_path}", flush=True)
    trainer.fit(
        module,
        train_dataloaders=loaders["train"],
        val_dataloaders=loaders["val"],
        ckpt_path=checkpoint_path,
    )
    best_path = trainer.checkpoint_callback.best_model_path
    if not best_path:
        raise RuntimeError("No best checkpoint was produced")
    tester = student.setup_trainer(is_test=True)
    results = tester.test(
        module, dataloaders=loaders["test"], ckpt_path=best_path
    )[0]
    results["teacher_checkpoints"] = [
        str(path) for path in resolved_teacher_checkpoints
    ]
    results["student_checkpoint"] = best_path
    (record_dir / "result.json").write_text(
        json.dumps(results, indent=2, default=float), encoding="utf-8"
    )
    print(json.dumps(results, indent=2, default=float), flush=True)


if __name__ == "__main__":
    main()
