"""Run the seed-33 public Track 2 CTNet screen on Windows."""

from run_nb002_eegnet import main


if __name__ == "__main__":
    main(experiment_id="NB-004", seed=33, model="ctnet", description=__doc__)
