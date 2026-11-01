"""Run seed-33 EEGNet distillation from the three-CTNet ensemble."""

from run_nb007_distillation import default_ensemble_checkpoints, main


if __name__ == "__main__":
    main(
        experiment_id="NB-011",
        kd_weight=0.05,
        temperature=2.0,
        cache_teacher_logits=True,
        teacher_checkpoints=default_ensemble_checkpoints(),
        description=__doc__,
    )
