"""Evaluate a validation-weighted three-member CTNet logit ensemble."""

from run_nb013_ctnet_ensemble import main


if __name__ == "__main__":
    main(
        experiment_id="NB-016",
        checkpoint_ids=("NB-004", "NB-005", "NB-006"),
        seeds=(33, 34, 35),
        weight_mode="validation_bal_acc",
        description=__doc__,
    )
