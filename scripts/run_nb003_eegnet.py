"""Run the seed-35 public Track 2 EEGNet replication on Windows."""

from run_nb002_eegnet import main


if __name__ == "__main__":
    main(experiment_id="NB-003", seed=35, description=__doc__)
