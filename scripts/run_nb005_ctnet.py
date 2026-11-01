"""Run the seed-34 public Track 2 CTNet replication on Windows."""

from run_nb002_eegnet import main


if __name__ == "__main__":
    main(experiment_id="NB-005", seed=34, model="ctnet", description=__doc__)
