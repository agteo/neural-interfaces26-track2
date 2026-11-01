"""Evaluate a validation-weighted three-REVE probability ensemble.

NB-022 fixes its only selection rule before public evaluation: each member's
weight is its standalone validation streamed balanced accuracy, normalized to
sum to one. Members emit probabilities; their weighted mixture is converted
to log probabilities so it remains compatible with NeuralBench evaluation.
"""

from run_nb013_ctnet_ensemble import main


if __name__ == "__main__":
    main(
        experiment_id="NB-022",
        checkpoint_ids=("NB-017", "NB-018", "NB-019"),
        seeds=(33, 34, 35),
        model="reve",
        weight_mode="validation_bal_acc",
        aggregation="probabilities",
        description=__doc__,
    )
