#Measure how long ORC takes per jet, using real JetClass jets
import os
import sys

this_file = os.path.abspath(__file__)
scripts_folder = os.path.dirname(this_file)
project_folder = os.path.dirname(scripts_folder)
sys.path.insert(0, project_folder)

import numpy as np

from geocouple import paths
from geocouple.config import load_config
from geocouple.data.jetclass import load_root
from geocouple.geometry.orc import time_orc


def main():
    """
    Time each ORC method at each radius on a random sample of jets
    """
    # read the settings for this script.
    pipeline_config = load_config(paths.PIPELINE_CONFIG)
    settings = pipeline_config["time_orc"]
    n_jets = settings["n"]

    # load jets from the example file
    # We load more jets than we need (5 times as many, and at least 400)
    # so there is a bigger pool to pick from. spread=True takes them from
    # all through the file, because the file is sorted by class
    example_file = paths.EXAMPLE_FILE
    print(f"file: {example_file}")
    jets_to_load = max(n_jets * 5, 400)
    data = load_root(example_file, max_events=jets_to_load, spread=True)

    # pick n_jets of them at random
    # Using a fixed seed means we get the same jets every time we run this
    rng = np.random.default_rng(settings["seed"])
    total_loaded = len(data["label"])
    chosen = rng.choice(total_loaded, n_jets, replace=False)

    # for each chosen jet get the position of its real particles
    jets = []
    particle_counts = []
    for i in chosen:
        # mask is True for real particles and False for padding
        # so its sum is the number of real particles in this jet
        n_particles = int(data["mask"][i].sum())

        # real particles come first so we keep the first n_particles
        # Column 0 is delta eta and column 1 is delta phi.
        deta = data["points"][i, :n_particles, 0]
        dphi = data["points"][i, :n_particles, 1]

        jets.append((deta, dphi))
        particle_counts.append(n_particles)
    print(f"{n_jets} jets, mean particles {np.mean(particle_counts):.1f}")

    # time ORC for every radius and every method
    methods = list(settings["methods"])
    for radius in settings["radii"]:
        timings = time_orc(jets, radius, methods=methods)

        for method, stats in timings.items():
            edges_mean = stats["n_edges_mean"]
            edges_max = stats["n_edges_max"]
            mean_ms = 1000 * stats["mean_s"]
            max_ms = 1000 * stats["max_s"]
            ms_per_edge = stats["ms_per_edge"]

            print(f"r={radius:<5g} {method:<9s} edges mean {edges_mean:7.1f} max {edges_max:5d}  "
                  f"t mean {mean_ms:7.1f} ms  max {max_ms:7.1f} ms  {ms_per_edge:.3f} ms/edge")

if __name__ == "__main__":
    main()
