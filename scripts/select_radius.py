#Run the curvature test on some training jets and pick the radius
import os
import sys

this_file = os.path.abspath(__file__)
scripts_folder = os.path.dirname(this_file)
project_folder = os.path.dirname(scripts_folder)
sys.path.insert(0, project_folder)

import numpy as np

from geocouple import paths
from geocouple.config import load_config
from geocouple.data.jetclass import list_root_files, load_root
from geocouple.data.sources import count_entries, list_source_files, read_source
from geocouple.diagnostic.select_radius import run_construction_sweep, run_radius_sweep, select_radius


def load_jets(settings):
    """
    Read jets the sweep scores: one file per class

    JetClass reads paths.DIAGNOSTIC_DIR -- jetnet and jetset read the prepared train split (every class file for JetNet the one file for JetSet).

    :param settings: the select_radius section of configs/pipeline.yaml
    :return: tuple (points, mask, labels, pt, number of files); pt is (N, P), used by kt graphs
    """
    dataset = settings.get("dataset", "jetclass")
    point_parts = []
    mask_parts = []
    label_parts = []
    pt_parts = []
    if dataset == "jetclass":
        files = list_root_files(paths.DIAGNOSTIC_DIR, paths.DIAGNOSTIC_PATTERN)
        for file_name in files:
            jets = load_root(file_name, max_events=settings["per_file"], spread=settings["spread"])
            point_parts.append(jets["points"])
            mask_parts.append(jets["mask"])
            label_parts.append(jets["label"])
            pt_parts.append(np.hypot(jets["vectors"][:, 0, :], jets["vectors"][:, 1, :]))
    elif dataset in ("jetnet", "jetset"):
        folder, pattern, unused_cap = paths.split_location(f"{dataset}_train")
        files = list_source_files(folder, pattern)
        for file_name in files:
            n_rows = min(count_entries(file_name), settings["per_file"])
            jets = read_source(file_name, np.arange(n_rows))
            point_parts.append(jets["points"])
            mask_parts.append(jets["mask"])
            label_parts.append(jets["label"])
            pt_parts.append(np.hypot(jets["vectors"][:, 0, :], jets["vectors"][:, 1, :]))
    else:
        raise ValueError(f"the diagnostic needs class labels; dataset {dataset} has none (QM9's radius is 1.8 A, the bond length)")
    return (np.concatenate(point_parts), np.concatenate(mask_parts), np.concatenate(label_parts), np.concatenate(pt_parts), len(files))


def main():
    """
    Load jets run radius sweep and then print the choice and save the table
    """
    pipeline_config = load_config(paths.PIPELINE_CONFIG)
    settings = pipeline_config["select_radius"]
    curvature = settings["curvature"]   # "orc" or "frc"
    dataset = settings.get("dataset", "jetclass")

    points, mask, labels, pt, n_files = load_jets(settings)
    classes_present = sorted(set(labels.tolist()))
    print(f"{dataset}: {len(labels)} jets from {n_files} files; classes present: {classes_present}")

    # a list of constructions -- each read against the complete graph and against its own
    # permutation null (settings constructions and n_perm).
    constructions = settings.get("constructions")
    if constructions:
        table = run_construction_sweep(points, mask, labels, constructions, pt=pt, curvature=curvature,
                                       n_boot=settings["n_boot"], n_perm=settings.get("n_perm", 200),
                                       min_jets_per_cell=settings["min_jets_per_cell"], workers=settings["workers"])
        print(table.to_string(index=False))
        print(f"\nparticle-count bins: {table.attrs['bins']}")
        if dataset == "jetclass":
            output_file = paths.results_file(f"constructions_{curvature}.csv")
        else:
            output_file = paths.results_file(f"constructions_{curvature}_{dataset}.csv")
        table.to_csv(output_file, index=False)
        print(f"wrote {output_file}")
        return

    # score every radius -- this is the slow part
    table = run_radius_sweep(points, mask, labels, settings["radii"], curvature=curvature, n_boot=settings["n_boot"], min_jets_per_cell=settings["min_jets_per_cell"], workers=settings["workers"])

    print(table.to_string(index=False))
    print(f"\nparticle-count bins: {table.attrs['bins']}")

    # pick best radius in two ways and print both -- the raw score is the one to trust for ORC
    raw_choice = select_radius(table)
    print(f"selected radius ({curvature}), raw W1 score (use this for ORC): {raw_choice}")

    # normalized score is only a second check for FRC
    normalized_choice = select_radius(table, "excess_over_complete_norm")
    print(f"selected radius ({curvature}), normalized score (FRC check only): {normalized_choice}")

    if curvature == "frc":
        print("NOTE: raw FRC separation tracks curvature scale (degree); select the radius with curvature: orc.")

    # save  table as a CSV file
    if dataset == "jetclass":
        output_file = paths.results_file(f"radius_{curvature}.csv")
    else:
        output_file = paths.results_file(f"radius_{curvature}_{dataset}.csv")
    table.to_csv(output_file, index=False)
    print(f"wrote {output_file}")

if __name__ == "__main__":
    main()
