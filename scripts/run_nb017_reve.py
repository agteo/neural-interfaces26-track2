"""Run the seed-33 pretrained REVE adaptation screen on Windows."""

from run_nb002_eegnet import main


if __name__ == "__main__":
    main(experiment_id="NB-017", seed=33, model="reve", description=__doc__)
