"""Evaluate the predeclared four-member CTNet mean-logit ensemble."""

from run_nb013_ctnet_ensemble import main


if __name__ == "__main__":
    main(
        experiment_id="NB-015",
        checkpoint_ids=("NB-004", "NB-005", "NB-006", "NB-014"),
        seeds=(33, 34, 35, 36),
        description=__doc__,
    )
