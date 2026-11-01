"""Audit frozen REVE checkpoints on validation data only; no test evaluation."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from neuralbench_windows import install_windows_resource_shim
from run_nb013_ctnet_ensemble import checkpoint_for, restore_full_brain_module, sha256


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "NB-021"
MEMBERS = (("NB-017", 33), ("NB-018", 34), ("NB-019", 35))


def macro_recall(targets: torch.Tensor, predictions: torch.Tensor, n_classes: int) -> float:
    """Return balanced accuracy from class recalls without sklearn dependency."""
    encoded = targets * n_classes + predictions
    matrix = torch.bincount(encoded, minlength=n_classes**2).reshape(n_classes, n_classes)
    support = matrix.sum(dim=1)
    recalls = torch.where(support > 0, matrix.diag() / support, torch.nan)
    return float(torch.nanmean(recalls))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate checkpoint identity and the shared split, then exit.",
    )
    args = parser.parse_args()
    install_windows_resource_shim()

    from neuralbench.config_manager import get_config
    from neuralbench.experiment_config import apply_cluster, build_experiment_configs
    from neuralbench.main import Experiment

    checkpoints = [checkpoint_for(experiment) for experiment, _ in MEMBERS]

    def config_for(seed: int, checkpoint: Path):
        configs = build_experiment_configs("eeg", "_motor_imagery_stream", model="reve")
        matching = [config for config in configs if config.get("seed") == seed]
        if len(matching) != 1:
            raise RuntimeError(f"Expected exactly one REVE config for seed {seed}")
        config = matching[0]
        config["seed"] = seed
        config["data.seed"] = seed
        config["data.num_workers"] = 0
        config["wandb_config"] = None
        config["delete_checkpoints_on_exit"] = False
        config["pretrained_weights_fname"] = str(checkpoint)
        config["infra.folder"] = str(PROJECT_ROOT.parent / "r" / "NB021")
        apply_cluster(config, None)
        return config

    configs = [
        config_for(seed, checkpoint)
        for (_, seed), checkpoint in zip(MEMBERS, checkpoints, strict=True)
    ]
    split_signatures = [
        (
            config["data.study.split.split_by"],
            config["data.study.split.valid_random_state"],
            config["data.study.split.test_random_state"],
        )
        for config in configs
    ]
    if len(set(split_signatures)) != 1:
        raise RuntimeError(f"REVE members do not share a validation split: {split_signatures}")
    if args.preflight:
        print(
            json.dumps(
                {
                    "status": "preflight-passed",
                    "members": [str(path) for path in checkpoints],
                    "sha256": [sha256(path) for path in checkpoints],
                    "shared_split": split_signatures[0],
                    "data_scope": "validation only",
                },
                indent=2,
            ),
            flush=True,
        )
        return

    experiments = [Experiment.model_validate(config) for config in configs]
    loaders = experiments[0].data.prepare()
    for experiment, checkpoint in zip(experiments, checkpoints, strict=True):
        experiment.prepare_pl_module(loaders["train"], loaders["val"])
        assert experiment._brain_module is not None
        restore_full_brain_module(experiment._brain_module, checkpoint)
    modules = [experiment._brain_module for experiment in experiments]
    if any(module is None for module in modules):
        raise RuntimeError("NeuralBench did not prepare every REVE member")
    modules = [module for module in modules if module is not None]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_predictions: list[torch.Tensor] = []
    targets: torch.Tensor | None = None
    member_reports = []
    for (experiment_id, _seed), module in zip(MEMBERS, modules, strict=True):
        module.to(device).eval()
        member_predictions = []
        member_targets = []
        logit_stds = []
        confidences = []
        with torch.inference_mode():
            for batch in loaders["val"]:
                batch = batch.to(str(device))
                logits = module.model_forward(batch)
                probabilities = logits.softmax(dim=1)
                member_predictions.append(probabilities.argmax(dim=1).cpu())
                member_targets.append(batch.data["target"].argmax(dim=1).cpu())
                logit_stds.append(logits.std(dim=1).cpu())
                confidences.append(probabilities.max(dim=1).values.cpu())
        predictions = torch.cat(member_predictions)
        current_targets = torch.cat(member_targets)
        if targets is None:
            targets = current_targets
        elif not torch.equal(targets, current_targets):
            raise RuntimeError("Validation target ordering differs across REVE members")
        all_predictions.append(predictions)
        class_counts = torch.bincount(predictions, minlength=3)
        member_reports.append(
            {
                "experiment": experiment_id,
                "validation_balanced_accuracy": macro_recall(current_targets, predictions, 3),
                "prediction_counts": class_counts.tolist(),
                "prediction_fractions": (class_counts / class_counts.sum()).tolist(),
                "mean_logit_std": float(torch.cat(logit_stds).mean()),
                "mean_confidence": float(torch.cat(confidences).mean()),
            }
        )
        module.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    assert targets is not None
    agreements = {}
    for left, (left_id, _) in enumerate(MEMBERS):
        for right, (right_id, _) in enumerate(MEMBERS[left + 1 :], start=left + 1):
            agreements[f"{left_id}-{right_id}"] = float(
                (all_predictions[left] == all_predictions[right]).float().mean()
            )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record_dir = Path(get_config()["SAVE_DIR"]) / EXPERIMENT_ID / stamp
    record_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "audit-completed",
        "scope": "shared validation split only; no public-test loader used",
        "members": member_reports,
        "pairwise_prediction_agreement": agreements,
        "checkpoints": [str(path) for path in checkpoints],
        "sha256": [sha256(path) for path in checkpoints],
    }
    (record_dir / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
