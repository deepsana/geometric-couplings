import os
import sys

project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_folder)

from geocouple.config import experiment_name_from_command_line, load_experiment, run_settings
from geocouple.training.train import train_one


def main():
    """
    Train the experiment once for every seed in its run settings.
    """
    # read the experiment name and load its settings
    experiment_name = experiment_name_from_command_line()
    config = load_experiment(experiment_name)

    # seeds, output folder and device
    run = run_settings(config)

    # make the output folder if it does not exist yet
    os.makedirs(run["out"], exist_ok=True)

    print(f"experiment {config['experiment_name']}  seeds {run['seeds']}  out {run['out']}")

    # train one model per seed
    for seed in run["seeds"]:
        train_one(config, seed, run["out"], device=run["device"])


if __name__ == "__main__":
    main()