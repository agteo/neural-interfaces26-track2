"""Run the fixed REVE replication at seed 34 on Windows."""

from run_nb002_eegnet import main


if __name__ == "__main__":
    main(experiment_id="NB-018", seed=34, model="reve", description=__doc__)
