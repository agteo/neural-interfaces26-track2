"""Run the seed-34 public Track 2 EEGNet replication on Windows."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from neuralbench_windows import install_windows_resource_shim


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "NB-002"
SEED = 34


def command_output(command: list[str]) -> str | None:
    """Return a short command result without making provenance fatal."""
    try:
        return subprocess.check_output(
            command, cwd=PROJECT_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def enable_epoch_resume(experiment_id: str) -> None:
    """Add full-state epoch checkpoints and resume training from ``last.ckpt``.

    NeuralBench's built-in checkpoint is deliberately weights-only, because it
    is intended for final evaluation and submission. A second Lightning
    checkpoint is required to preserve optimizer, scheduler, and epoch state.
    """
    from lightning.pytorch.callbacks import ModelCheckpoint
    from neuralbench.main import Experiment

    original_setup_trainer = Experiment.setup_trainer

    def setup_trainer_with_resume(
        self, is_test: bool = False, limit_train_batches: int | None = None
    ):
        trainer = original_setup_trainer(
            self, is_test=is_test, limit_train_batches=limit_train_batches
        )
        if not is_test:
            trainer.callbacks.append(
                ModelCheckpoint(
                    dirpath=self.infra.uid_folder(),
                    save_last=True,
                    save_top_k=0,
                    save_weights_only=False,
                    enable_version_counter=False,
                )
            )
        return trainer

    def fit_with_resume(self, trainer, train_loader, valid_loader) -> None:
        msg = "Prepare the BrainModule first with self.prepare_pl_module()"
        assert self._brain_module is not None, msg
        if self.validate_before_training:
            trainer.validate(
                model=self._brain_module, dataloaders=[valid_loader]
            )
        resume_path = self.infra.uid_folder() / "last.ckpt"
        if resume_path.exists():
            print(f"Resuming {experiment_id} from {resume_path}", flush=True)
            trainer.fit(
                model=self._brain_module,
                train_dataloaders=train_loader,
                val_dataloaders=valid_loader,
                ckpt_path=str(resume_path),
            )
        else:
            trainer.fit(
                model=self._brain_module,
                train_dataloaders=train_loader,
                val_dataloaders=valid_loader,
            )

    Experiment.setup_trainer = setup_trainer_with_resume
    Experiment.fit = fit_with_resume


def main(
    experiment_id: str = EXPERIMENT_ID,
    seed: int = SEED,
    model: str = "eegnet",
    description: str | None = __doc__,
) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--debug", action="store_true", help="Use NeuralBench's smoke test"
    )
    parser.add_argument(
        "--retry", action="store_true", help="Retry a failed cache entry"
    )
    parser.add_argument(
        "--force", action="store_true", help="Recompute an existing entry"
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help=(
            "Start from epoch zero even if an interrupted-run checkpoint "
            "exists"
        ),
    )
    args = parser.parse_args()

    install_windows_resource_shim()

    from neuralbench.config_manager import get_config
    from neuralbench.experiment_config import (
        apply_cluster,
        build_experiment_configs,
    )
    from neuralbench.main import BenchmarkAggregator
    from neuralbench.plots._constants import DEFAULT_EVAL_MODE

    configs = build_experiment_configs(
        "eeg",
        "_motor_imagery_stream",
        model=model,
        debug=args.debug,
        retry=args.retry,
        force=args.force,
    )
    configs = [config for config in configs if config.get("seed") == seed]
    if len(configs) != 1:
        raise RuntimeError(
            f"Expected one seed-{seed} {model} config, got {len(configs)}"
        )

    config = configs[0]
    config["seed"] = seed
    config["data.seed"] = seed
    config["delete_checkpoints_on_exit"] = False
    config["wandb_config"] = None
    config["data.num_workers"] = 0
    # Inline execution keeps the Windows shim active and avoids long Exca
    # paths.
    apply_cluster(config, None)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    save_dir = Path(get_config()["SAVE_DIR"])
    record_dir = save_dir / experiment_id / stamp
    record_dir.mkdir(parents=True, exist_ok=False)
    compact_run_dir = save_dir.parent / "r" / experiment_id.replace("-", "")
    compact_run_dir.mkdir(parents=True, exist_ok=True)
    config["infra.folder"] = str(compact_run_dir)
    if not args.no_resume and not args.force:
        enable_epoch_resume(experiment_id)
    config.to_yaml(record_dir / "resolved-config.yaml")
    (record_dir / "run-folder.txt").write_text(
        f"{compact_run_dir}\n", encoding="utf-8"
    )
    (record_dir / "resume-policy.txt").write_text(
        "Automatic resume from full-state last.ckpt is enabled.\n"
        if not args.no_resume and not args.force
        else "Resume disabled for this invocation.\n",
        encoding="utf-8",
    )
    (record_dir / "environment.json").write_text(
        json.dumps(
            {
                "timestamp_utc": stamp,
                "platform": platform.platform(),
                "python": sys.version,
                "project_commit": command_output(["git", "rev-parse", "HEAD"]),
                "nvidia_smi": command_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,driver_version",
                        "--format=csv,noheader",
                    ]
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"{experiment_id} records: {record_dir}", flush=True)
    print(config.to_yaml(), flush=True)

    aggregator = BenchmarkAggregator(
        experiments=configs,
        debug=args.debug,
        device="eeg",
        eval_mode=DEFAULT_EVAL_MODE,
    )
    aggregator.prepare()


if __name__ == "__main__":
    main()
