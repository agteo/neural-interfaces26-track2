"""Audit CTNet-ensemble and REVE complementarity on validation data only.

This script intentionally never opens a public-test loader. Each model family
uses its own native NeuralBench preprocessing; it compares predictions only
after proving the validation targets have exactly the same order.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from neuralbench_windows import install_windows_resource_shim
from run_nb013_ctnet_ensemble import checkpoint_for, restore_full_brain_module, sha256


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "NB-023"
CTNET_MEMBERS = (("NB-004", 33), ("NB-005", 34), ("NB-006", 35))
REVE_MEMBER = ("NB-018", 34)
N_CLASSES = 3


def macro_recall(targets: torch.Tensor, predictions: torch.Tensor) -> float:
    encoded = targets * N_CLASSES + predictions
    matrix = torch.bincount(encoded, minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES)
    support = matrix.sum(dim=1)
    recalls = torch.where(support > 0, matrix.diag() / support, torch.nan)
    return float(torch.nanmean(recalls))


def config_for(model: str, seed: int, checkpoint: Path, run_folder: str):
    from neuralbench.experiment_config import apply_cluster, build_experiment_configs

    configs = build_experiment_configs("eeg", "_motor_imagery_stream", model=model)
    matching = [config for config in configs if config.get("seed") == seed]
    if len(matching) == 1:
        config = matching[0]
    elif not matching:
        templates = [config for config in configs if config.get("seed") == 33]
        if len(templates) != 1:
            raise RuntimeError(f"Could not find a {model} seed-33 template")
        config = templates[0]
    else:
        raise RuntimeError(f"Expected one {model} seed-{seed} config, found {len(matching)}")
    config["seed"] = seed
    config["data.seed"] = seed
    config["data.num_workers"] = 0
    config["wandb_config"] = None
    config["delete_checkpoints_on_exit"] = False
    config["pretrained_weights_fname"] = str(checkpoint)
    config["infra.folder"] = str(PROJECT_ROOT.parent / "r" / run_folder)
    apply_cluster(config, None)
    return config


def collect_probabilities(module, loader, device: torch.device):
    module.to(device).eval()
    probabilities, targets = [], []
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(str(device))
            probabilities.append(module.model_forward(batch).softmax(dim=1).cpu())
            targets.append(batch.data["target"].argmax(dim=1).cpu())
    module.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.cat(probabilities), torch.cat(targets)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Verify checkpoint identity and fixed split settings, then exit.",
    )
    args = parser.parse_args()
    install_windows_resource_shim()

    from neuralbench.config_manager import get_config
    from neuralbench.main import Experiment

    ctnet_checkpoints = [checkpoint_for(identifier) for identifier, _ in CTNET_MEMBERS]
    reve_checkpoint = checkpoint_for(REVE_MEMBER[0])
    ctnet_configs = [
        config_for("ctnet", seed, checkpoint, "NB023")
        for (_, seed), checkpoint in zip(CTNET_MEMBERS, ctnet_checkpoints, strict=True)
    ]
    reve_config = config_for("reve", REVE_MEMBER[1], reve_checkpoint, "NB023")
    configs = [*ctnet_configs, reve_config]
    split_signatures = [
        (
            config["data.study.split.split_by"],
            config["data.study.split.valid_random_state"],
            config["data.study.split.test_random_state"],
        )
        for config in configs
    ]
    if len(set(split_signatures)) != 1:
        raise RuntimeError(f"Families do not share one fixed split: {split_signatures}")
    if args.preflight:
        print(
            json.dumps(
                {
                    "status": "preflight-passed",
                    "ctnet_members": [str(path) for path in ctnet_checkpoints],
                    "reve_member": str(reve_checkpoint),
                    "sha256": [*(sha256(path) for path in ctnet_checkpoints), sha256(reve_checkpoint)],
                    "shared_split": split_signatures[0],
                    "data_scope": "validation only; no public-test loader",
                },
                indent=2,
            ),
            flush=True,
        )
        return

    # CTNet uses its existing native data path. Average probability outputs to
    # avoid any scale mismatch among the three independently trained members.
    ctnet_experiments = [Experiment.model_validate(config) for config in ctnet_configs]
    ctnet_loaders = ctnet_experiments[0].data.prepare()
    ctnet_modules = []
    for experiment in ctnet_experiments:
        experiment.prepare_pl_module(ctnet_loaders["train"], ctnet_loaders["val"])
        if experiment._brain_module is None:
            raise RuntimeError("NeuralBench did not prepare a CTNet member")
        ctnet_modules.append(experiment._brain_module)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctnet_outputs = [collect_probabilities(module, ctnet_loaders["val"], device) for module in ctnet_modules]
    ctnet_probabilities = torch.stack([output[0] for output in ctnet_outputs]).mean(dim=0)
    ctnet_targets = ctnet_outputs[0][1]
    if any(not torch.equal(ctnet_targets, output[1]) for output in ctnet_outputs[1:]):
        raise RuntimeError("Validation target ordering differs across CTNet members")

    # REVE gets its distinct native preprocessing and then a full checkpoint
    # restore because its trained probe/LoRA wrapper is not restored by the
    # backbone-only pretrained-weight path.
    reve_experiment = Experiment.model_validate(reve_config)
    reve_loaders = reve_experiment.data.prepare()
    reve_experiment.prepare_pl_module(reve_loaders["train"], reve_loaders["val"])
    if reve_experiment._brain_module is None:
        raise RuntimeError("NeuralBench did not prepare the REVE member")
    restore_full_brain_module(reve_experiment._brain_module, reve_checkpoint)
    reve_probabilities, reve_targets = collect_probabilities(
        reve_experiment._brain_module, reve_loaders["val"], device
    )
    if not torch.equal(ctnet_targets, reve_targets):
        raise RuntimeError(
            "CTNet and REVE validation target ordering differs; cross-family fusion is unsafe"
        )

    ctnet_predictions = ctnet_probabilities.argmax(dim=1)
    reve_predictions = reve_probabilities.argmax(dim=1)
    fused_predictions = ((ctnet_probabilities + reve_probabilities) / 2).argmax(dim=1)
    ctnet_correct = ctnet_predictions == ctnet_targets
    reve_correct = reve_predictions == reve_targets
    report = {
        "status": "audit-completed",
        "scope": "shared validation targets under native CTNet and REVE preprocessing only; no public-test loader used",
        "ctnet_probability_ensemble_validation_balanced_accuracy": macro_recall(
            ctnet_targets, ctnet_predictions
        ),
        "reve_nb018_validation_balanced_accuracy": macro_recall(reve_targets, reve_predictions),
        "equal_probability_fusion_validation_balanced_accuracy": macro_recall(
            ctnet_targets, fused_predictions
        ),
        "prediction_agreement": float((ctnet_predictions == reve_predictions).float().mean()),
        "ctnet_only_correct_fraction": float((ctnet_correct & ~reve_correct).float().mean()),
        "reve_only_correct_fraction": float((reve_correct & ~ctnet_correct).float().mean()),
        "both_correct_fraction": float((ctnet_correct & reve_correct).float().mean()),
        "both_wrong_fraction": float((~ctnet_correct & ~reve_correct).float().mean()),
        "oracle_either_correct_balanced_accuracy": macro_recall(
            ctnet_targets, torch.where(ctnet_correct, ctnet_predictions, reve_predictions)
        ),
        "ctnet_members": [str(path) for path in ctnet_checkpoints],
        "reve_member": str(reve_checkpoint),
        "sha256": [*(sha256(path) for path in ctnet_checkpoints), sha256(reve_checkpoint)],
        "predeclared_candidate": "equal-probability CTNet-ensemble + NB-018 REVE late fusion",
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record_dir = Path(get_config()["SAVE_DIR"]) / EXPERIMENT_ID / stamp
    record_dir.mkdir(parents=True, exist_ok=False)
    (record_dir / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
