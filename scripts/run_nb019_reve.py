"""Run the fixed REVE replication at seed 35 on Windows."""

from run_nb002_eegnet import main


if __name__ == "__main__":
    main(experiment_id="NB-019", seed=35, model="reve", description=__doc__)
