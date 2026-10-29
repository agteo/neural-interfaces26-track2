"""Run the retained-checkpoint public Track 2 EEGNet baseline on Windows."""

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


def command_output(command: list[str]) -> str | None:
    """Return a short command result without making provenance
    collection fatal.

    Provenance collection must not prevent an otherwise valid training run.
    """
    try:
        return subprocess.check_output(
            command, cwd=PROJECT_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Use NeuralBench's small smoke-test run",
    )
    parser.add_argument(
        "--retry",
        action="store_true",
        help="Retry a previously failed cache entry",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute an existing baseline cache entry",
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
        model="eegnet",
        debug=args.debug,
        retry=args.retry,
        force=args.force,
    )
    configs = [config for config in configs if config.get("seed") == 33]
    if len(configs) != 1:
        raise RuntimeError(
            f"Expected one seed-33 EEGNet config, got {len(configs)}"
        )

    config = configs[0]
    config["seed"] = 33
    config["data.seed"] = 33
    config["delete_checkpoints_on_exit"] = False
    config["wandb_config"] = None
    config["data.num_workers"] = 0
    # Run inline so the Windows compatibility shim stays active and avoid long
    # Exca paths produced by the default local-worker backend.
    apply_cluster(config, None)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record_dir = Path(get_config()["SAVE_DIR"]) / "NB-001" / stamp
    record_dir.mkdir(parents=True, exist_ok=False)
    # Exca adds a verbose configuration UID and temporary filenames below this
    # directory. Keep it short enough for Windows' legacy path-length limit.
    compact_run_dir = Path(get_config()["SAVE_DIR"]).parent / "r" / "NB001"
    compact_run_dir.mkdir(parents=True, exist_ok=True)
    config["infra.folder"] = str(compact_run_dir)
    config.to_yaml(record_dir / "resolved-config.yaml")
    (record_dir / "run-folder.txt").write_text(
        f"{compact_run_dir}\n", encoding="utf-8"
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
    print(f"NB-001 records: {record_dir}", flush=True)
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

