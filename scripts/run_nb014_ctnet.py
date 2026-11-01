"""Run a fresh CTNet seed-36 member for the predeclared ensemble expansion."""

from run_nb002_eegnet import main


if __name__ == "__main__":
    main(experiment_id="NB-014", seed=36, model="ctnet", description=__doc__)
