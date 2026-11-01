"""Evaluate the fixed three-REVE mean-logit ensemble."""

from run_nb013_ctnet_ensemble import main


if __name__ == "__main__":
    main(
        experiment_id="NB-020",
        checkpoint_ids=("NB-017", "NB-018", "NB-019"),
        seeds=(33, 34, 35),
        model="reve",
        description=__doc__,
    )
