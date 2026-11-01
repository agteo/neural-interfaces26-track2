"""Evaluate a leakage-safe three-seed CTNet logit ensemble on the public split."""

from __future__ import annotations

import hashlib
import json
import argparse
import copy
from datetime import datetime, timezone
from pathlib import Path

import torch

from neuralbench_windows import install_windows_resource_shim


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ID = "NB-013"
DEFAULT_CHECKPOINT_IDS = ("NB-004", "NB-005", "NB-006")
DEFAULT_SEEDS = (33, 34, 35)
CHECKPOINT_RUNS = {
    "NB-004": ("NB004", "681DE0A9F995748D04A8244441C1255E67FD3EF6F0EAF728722BF92F372E5318"),
    "NB-005": ("NB005", "90774D347B40115229EFA7C44907A5BC5D39677031932FD555BBCC7A58E9FD62"),
    "NB-006": ("NB006", "05066C701792EB1F4DF85F975FD774EB0199F33356B50F28536D8380EFD75703"),
    "NB-014": ("NB014", "C7111873EA87B47D280AF3369F507100FB56AD95729889D7120D51373AD5CF35"),
    "NB-017": ("NB017", "C708F12A1C2A6813949E8E42F90DFBCBE40A29B3ABBC0703B103B124785A1896"),
    "NB-018": ("NB018", "E93297E208B9328CE8E6C5EA8671969F572B6E50BF52D8D111C7DA716C9CEEA5"),
    "NB-019": ("NB019", "C1C5757B295A730F34B188FB036519852CC5C050CD4F4F0A097AAF907A25F8E9"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_for(experiment: str) -> Path:
    run_folder, expected_hash = CHECKPOINT_RUNS[experiment]
    candidates = list((PROJECT_ROOT.parent / "r" / run_folder).rglob("best.ckpt"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one retained {experiment} best.ckpt in {run_folder}; "
            f"found {len(candidates)}"
        )
    actual_hash = sha256(candidates[0])
    if actual_hash.lower() != expected_hash.lower():
        raise RuntimeError(
            f"{experiment} checkpoint SHA-256 differs from the recorded result: "
            f"{actual_hash}"
        )
    return candidates[0]


def restore_full_brain_module(module: torch.nn.Module, checkpoint_path: Path) -> None:
    """Restore a trained downstream head after NeuralBench builds its wrapper.

    ``pretrained_weights_fname`` is applied before a downstream wrapper is
    constructed. That is right for a foundation backbone but cannot restore a
    trained probe/LoRA head saved in a Lightning checkpoint. Load the complete
    BrainModule state here and require every model parameter to match.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    incompatible = module.load_state_dict(state, strict=False)
    missing_model = [key for key in incompatible.missing_keys if key.startswith("model.")]
    unexpected_model = [key for key in incompatible.unexpected_keys if key.startswith("model.")]
    if missing_model or unexpected_model:
        raise RuntimeError(
            "Full REVE checkpoint restore did not match the downstream model; "
            f"missing={missing_model}, unexpected={unexpected_model}"
        )


class Ensemble(torch.nn.Module):
    """Combine frozen classifier members while preserving stream resets."""

    def __init__(
        self, models: list[torch.nn.Module], weights: torch.Tensor | None = None
    ) -> None:
        super().__init__()
        self.models = torch.nn.ModuleList(models)
        if weights is None:
            weights = torch.full((len(models),), 1.0 / len(models))
        if weights.ndim != 1 or len(weights) != len(models):
            raise ValueError("Ensemble weights must contain one value per model")
        self.register_buffer("weights", weights / weights.sum())
        for parameter in self.models.parameters():
            parameter.requires_grad_(False)

    def member_logits(self, *args, **kwargs) -> torch.Tensor:
        return torch.stack([model(*args, **kwargs) for model in self.models])

    def forward(self, *args, **kwargs):
        logits = self.member_logits(*args, **kwargs)
        return (logits * self.weights[:, None, None]).sum(dim=0)

    def reset_state(self) -> None:
        for model in self.models:
            reset = getattr(model, "reset_state", None)
            if reset is not None:
                reset()


class ProbabilityEnsemble(Ensemble):
    """Average member probabilities and return equivalent log probabilities.

    Returning log probabilities preserves both argmax predictions and the
    expected classifier-output contract for NeuralBench's cross-entropy loss.
    """

    def forward(self, *args, **kwargs):
        logits = self.member_logits(*args, **kwargs)
        probabilities = torch.softmax(logits, dim=-1)
        combined = (probabilities * self.weights[:, None, None]).sum(dim=0)
        return combined.clamp_min(torch.finfo(combined.dtype).tiny).log()


def main(
    experiment_id: str = EXPERIMENT_ID,
    checkpoint_ids: tuple[str, ...] = DEFAULT_CHECKPOINT_IDS,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    model: str = "ctnet",
    weight_mode: str = "uniform",
    aggregation: str = "logits",
    description: str | None = __doc__,
) -> None:
    if len(checkpoint_ids) != len(seeds):
        raise ValueError("checkpoint_ids and seeds must have the same length")
    if weight_mode not in {"uniform", "validation_bal_acc"}:
        raise ValueError(f"Unknown weight mode: {weight_mode}")
    if aggregation not in {"logits", "probabilities"}:
        raise ValueError(f"Unknown aggregation: {aggregation}")
    aggregation_label = {
        ("uniform", "logits"): "arithmetic mean of pre-softmax logits",
        ("validation_bal_acc", "logits"): "validation-score-weighted mean of pre-softmax logits",
        ("uniform", "probabilities"): "arithmetic mean of softmax probabilities",
        ("validation_bal_acc", "probabilities"): "validation-score-weighted mean of softmax probabilities",
    }[(weight_mode, aggregation)]
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate checkpoint identity and fixed-split configuration, then exit.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Load members and run one streamed batch without training or scoring.",
    )
    args = parser.parse_args()
    if args.preflight and args.smoke:
        parser.error("choose either --preflight or --smoke")
    install_windows_resource_shim()

    from neuralbench.config_manager import get_config
    from neuralbench.experiment_config import apply_cluster, build_experiment_configs
    from neuralbench.main import Experiment

    # Every retained member uses the same fixed public subject split;
    # only model/data initialization seed changes across members.
    checkpoints = [checkpoint_for(identifier) for identifier in checkpoint_ids]

    def config_for(seed: int, checkpoint: Path):
        configs = build_experiment_configs("eeg", "_motor_imagery_stream", model=model)
        matching = [config for config in configs if config.get("seed") == seed]
        if len(matching) == 1:
            config = matching[0]
        elif len(matching) == 0:
            # NeuralBench's default grid exposes seeds 33--35 only. Further
            # ensemble members reproduce seed-33's architecture/template and
            # replace both random seeds below.
            templates = [config for config in configs if config.get("seed") == 33]
            if len(templates) != 1:
                raise RuntimeError(f"Could not find the {model} seed-33 template")
            config = templates[0]
        else:
            raise RuntimeError(f"Expected at most one {model} config for seed {seed}")
        config["seed"] = seed
        config["data.seed"] = seed
        config["data.num_workers"] = 0
        config["wandb_config"] = None
        config["delete_checkpoints_on_exit"] = False
        config["pretrained_weights_fname"] = str(checkpoint)
        config["infra.folder"] = str(PROJECT_ROOT.parent / "r" / experiment_id.replace("-", ""))
        apply_cluster(config, None)
        return config

    configs = [
        config_for(seed, checkpoint) for seed, checkpoint in zip(seeds, checkpoints, strict=True)
    ]
    splits = [config["data.study.split"] for config in configs]
    split_signature = [
        (split["split_by"], split["valid_random_state"], split["test_random_state"])
        for split in splits
    ]
    if len(set(split_signature)) != 1:
        raise RuntimeError(f"Ensemble members do not share one public split: {split_signature}")
    if args.preflight:
        print(
            json.dumps(
                {
                    "status": "preflight-passed",
                    "experiment_id": experiment_id,
                    "members": [str(path) for path in checkpoints],
                    "sha256": [sha256(path) for path in checkpoints],
                    "public_split": split_signature[0],
                    "aggregation": aggregation_label,
                    "weight_mode": weight_mode,
                    "training": "none",
                },
                indent=2,
            ),
            flush=True,
        )
        return
    experiments = [Experiment.model_validate(config) for config in configs]
    # The split random states are fixed across the seed series; the first
    # member supplies the canonical public test loader and metric configuration.
    loaders = experiments[0].data.prepare()
    for experiment, checkpoint in zip(experiments, checkpoints, strict=True):
        experiment.prepare_pl_module(loaders["train"], loaders["val"])
        if model == "reve":
            assert experiment._brain_module is not None
            restore_full_brain_module(experiment._brain_module, checkpoint)
    modules = [experiment._brain_module for experiment in experiments]
    if any(module is None for module in modules):
        raise RuntimeError("NeuralBench did not prepare every CTNet member")
    modules = [module for module in modules if module is not None]
    validation_scores: list[float] | None = None
    weights = None
    if weight_mode == "validation_bal_acc":
        validation_scores = []
        # This is the sole model-selection signal for NB-016. It uses the
        # shared validation split and never touches the public test loader.
        for experiment, module in zip(experiments, modules, strict=True):
            validator = experiment.setup_trainer(is_test=True)
            # Lightning metrics retain stream/group state. Validate a deep copy
            # so the final public-test module starts with completely fresh
            # metric objects and cannot mix validation/test stream groups.
            validation_module = copy.deepcopy(module)
            validation_result = validator.test(
                validation_module, dataloaders=loaders["val"]
            )[0]
            score = float(validation_result["test/bal_acc_stream_mean"])
            if score <= 0.0:
                raise RuntimeError(f"Invalid validation score for ensemble member: {score}")
            validation_scores.append(score)
        weights = torch.tensor(validation_scores, dtype=torch.float32)
        weights /= weights.sum()
    ensemble_class = Ensemble if aggregation == "logits" else ProbabilityEnsemble
    ensemble = ensemble_class([module.model for module in modules], weights=weights)
    reference = modules[0]
    reference.model = ensemble
    if args.smoke:
        batch = next(iter(loaders["test"]))
        reference.eval()
        with torch.no_grad():
            logits = reference.model_forward(batch)
        # ResetPerStream deep-copies the model at every new evaluation stream.
        # Exercise that contract here without computing test metrics.
        copy.deepcopy(reference.model)
        print(
            json.dumps(
                {
                    "status": "smoke-passed",
                    "logit_shape": list(logits.shape),
                    "device": str(logits.device),
                    "training": "none",
                    "evaluation": "none",
                    "weight_mode": weight_mode,
                    "validation_scores": validation_scores,
                    "weights": None if weights is None else weights.tolist(),
                },
                indent=2,
            ),
            flush=True,
        )
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    record_dir = Path(get_config()["SAVE_DIR"]) / experiment_id / stamp
    record_dir.mkdir(parents=True, exist_ok=False)
    for seed, config in zip(seeds, configs, strict=True):
        config.to_yaml(record_dir / f"ctnet-seed-{seed}-resolved-config.yaml")
    (record_dir / "ensemble.json").write_text(
        json.dumps(
            {
                "members": [str(path) for path in checkpoints],
                "sha256": [sha256(path) for path in checkpoints],
                "aggregation": aggregation_label,
                "weight_mode": weight_mode,
                "validation_scores": validation_scores,
                "weights": None if weights is None else weights.tolist(),
                "training": "none; inference-only ensemble",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    tester = experiments[0].setup_trainer(is_test=True)
    results = tester.test(reference, dataloaders=loaders["test"])[0]
    results["ensemble_members"] = [str(path) for path in checkpoints]
    results["aggregation"] = (
        "mean_logits"
        if aggregation == "logits" and weight_mode == "uniform"
        else "validation_weighted_logits"
        if aggregation == "logits"
        else "mean_probabilities"
        if weight_mode == "uniform"
        else "validation_weighted_probabilities"
    )
    results["weight_mode"] = weight_mode
    results["validation_scores"] = validation_scores
    results["weights"] = None if weights is None else weights.tolist()
    (record_dir / "result.json").write_text(
        json.dumps(results, indent=2, default=float), encoding="utf-8"
    )
    print(json.dumps(results, indent=2, default=float), flush=True)


if __name__ == "__main__":
    main()
