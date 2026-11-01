"""Run the seed-33 no-KD control in the distillation training harness."""

from run_nb007_distillation import main


if __name__ == "__main__":
    main(
        experiment_id="NB-008",
        kd_weight=0.0,
        cache_teacher_logits=False,
        description=__doc__,
    )
