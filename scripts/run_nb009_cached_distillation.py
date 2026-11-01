"""Run cached-logit seed-33 CTNet-to-EEGNet low-KD distillation."""

from run_nb007_distillation import main


if __name__ == "__main__":
    main(
        experiment_id="NB-009",
        kd_weight=0.1,
        temperature=2.0,
        cache_teacher_logits=True,
        description=__doc__,
    )
