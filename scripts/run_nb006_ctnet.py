"""Run the seed-35 public Track 2 CTNet replication on Windows."""

from run_nb002_eegnet import main


if __name__ == "__main__":
    main(experiment_id="NB-006", seed=35, model="ctnet", description=__doc__)
