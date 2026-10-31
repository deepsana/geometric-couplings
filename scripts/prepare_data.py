import os
import sys

this_file = os.path.abspath(__file__)
scripts_folder = os.path.dirname(this_file)
project_folder = os.path.dirname(scripts_folder)
sys.path.insert(0, project_folder)

from geocouple import paths
from geocouple.config import load_config
from geocouple.data import jetnet, jetset, qm9


def main():
    """
    Prepare dataset whose name was typed on the command line
    """
    if len(sys.argv) != 2 or sys.argv[1] not in ("jetnet", "qm9", "jetset"):
        sys.exit("usage: prepare_data.py jetnet | qm9 | jetset")
    dataset = sys.argv[1]

    # read settings from [prepare_data] section of the pipeline config --any missing setting gets the default shown here
    pipeline_config = load_config(paths.PIPELINE_CONFIG)
    settings = pipeline_config.get("prepare_data", {})
    overwrite = bool(settings.get("overwrite", False)) # replace files that already exist?
    download = bool(settings.get("download", True)) # download missing files? (JetNet, QM9)
    max_jets = settings.get("max_jets")   # keep at most this many jets (JetSet only)

    # find dataset's main folder
    root = paths.dataset_root(dataset)
    print(f"{dataset}: root {root}")

    # write split files -- each dataset has its own prepare_splits function, and each one returns list of files it wrote
    if dataset == "jetnet":
        files = jetnet.prepare_splits(root, download_missing=download, overwrite=overwrite)
    elif dataset == "qm9":
        files = qm9.prepare_splits(root, download_missing=download, overwrite=overwrite)
    else:
        files = jetset.prepare_splits(root, raw_files=paths.JETSET_RAW_FILES, overwrite=overwrite, max_jets=max_jets)

    for path in files:
        print(f"{path}")
    print(f"next: python scripts/build_cache.py   (the {dataset}_* splits are in configs/pipeline.yaml build_cache.jobs)")


if __name__ == "__main__":
    main()