import glob
import os

# the project folder
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# raw data folders
# curvature files save their source path relative to these folders,
# so if the data moves, edit these lines. the caches do not need to be built again
JETCLASS_ROOT = "/media/mule/scratch/JetClass"
JETNET_ROOT = "/media/mule/scratch/JetNet"
JETSET_ROOT = "/media/mule/scratch/JetSet"
# JetSet's own train/val/test files (4.5M / 0.56M / 0.56M jets)
JETSET_RAW_FILES = {"train": "mc-flavtag-ttbar-small-train.h5",
                    "val": "mc-flavtag-ttbar-small-valid.h5",
                    "test": "mc-flavtag-ttbar-small-test.h5"}

QM9_ROOT = "/media/mule/scratch/dshahi/qm9/"

# synthetic clouds, made by `python scripts/prepare_data.py synthetic`
# each version is saved as <SYNTHETIC_ROOT>/<version>/splits/<split>/synthetic.h5
SYNTHETIC_ROOT = "/media/mule/scratch/dshahi/geometric-couplings/synthetic"
SYNTHETIC_VERSIONS = ("curvature", "beyond_clustering", "degree", "null", "shapes")

# JetClass splits
TRAIN_DIR = os.path.join(JETCLASS_ROOT, "train")
VAL_DIR = os.path.join(JETCLASS_ROOT, "val_5M")
TEST_DIR = os.path.join(JETCLASS_ROOT, "test_20M")

# small JetClass example folders, for quick tests
EXAMPLE_TRAIN_DIR = os.path.join(JETCLASS_ROOT, "example-train")
EXAMPLE_VAL_DIR = os.path.join(JETCLASS_ROOT, "example-val")
EXAMPLE_TEST_DIR = os.path.join(JETCLASS_ROOT, "example-test")

EXAMPLE_FILE = os.path.join(JETCLASS_ROOT, "example", "JetClass_example_100k.root")

# files the radius diagnostic reads
DIAGNOSTIC_DIR = os.path.join(JETCLASS_ROOT, "example-train0")
DIAGNOSTIC_PATTERN = "*.root"

# curvature files: <CACHE_ROOT>/<split>/<graph folder>/*.h5
#CACHE_ROOT = os.path.join(JETCLASS_ROOT, "cache")
CACHE_ROOT = "/media/mule/scratch/dshahi/geometric-couplings/cache"

# checkpoints and results of each experiment: <RUNS_ROOT>/<experiment>/
RUNS_ROOT = os.path.join(REPO_ROOT, "runs")

# result tables, e.g. radius_orc_jetclass.csv
RESULTS_ROOT = os.path.join(REPO_ROOT, "results")

CONFIG_DIR = os.path.join(REPO_ROOT, "configs")
BASE_CONFIG = os.path.join(CONFIG_DIR, "base.yaml")
EXPERIMENTS_CONFIG = os.path.join(CONFIG_DIR, "experiments.yaml")
PIPELINE_CONFIG = os.path.join(CONFIG_DIR, "pipeline.yaml")

# which .root files each JetClass split reads, and how many jets to keep per file (None = all)
# files are named <class>_NNN.root with 100k jets each, so a pattern on NNN takes the
# same number of files from every class. "*_00[01].root" is 2 files (200k jets) per class
TRAIN_PATTERN = "*_00[01].root"
VAL_PATTERN = "*.root"
TEST_PATTERN = "*.root"  # "*_00[01].root" would make the test set 2M jets instead of 20M
EXAMPLE_PATTERN = "*.root"
TRAIN_MAX_EVENTS = None
VAL_MAX_EVENTS = None
TEST_MAX_EVENTS = None
EXAMPLE_MAX_EVENTS = 5000

JETNET_MAX_EVENTS = None
QM9_MAX_EVENTS = None
JETSET_MAX_EVENTS = None
SYNTHETIC_MAX_EVENTS = None


def split_location(split_name):
    """
    Folder, file pattern and jets per file for one split.

    :param split_name: e.g. train, example_val, jetnet_test, qm9_train, synth_shapes_val
    :return: (folder, file pattern, max jets per file or None)
    """
    # JetClass splits
    splits = {
        "train": (TRAIN_DIR, TRAIN_PATTERN, TRAIN_MAX_EVENTS),
        "val": (VAL_DIR, VAL_PATTERN, VAL_MAX_EVENTS),
        "test": (TEST_DIR, TEST_PATTERN, TEST_MAX_EVENTS),
        "example_train": (EXAMPLE_TRAIN_DIR, EXAMPLE_PATTERN, EXAMPLE_MAX_EVENTS),
        "example_val": (EXAMPLE_VAL_DIR, EXAMPLE_PATTERN, EXAMPLE_MAX_EVENTS),
        "example_test": (EXAMPLE_TEST_DIR, EXAMPLE_PATTERN, EXAMPLE_MAX_EVENTS),
    }
    # JetNet, QM9 and JetSet splits, e.g. jetnet_train
    for dataset_name, root, max_events in (("jetnet", JETNET_ROOT, JETNET_MAX_EVENTS),
                                           ("qm9", QM9_ROOT, QM9_MAX_EVENTS),
                                           ("jetset", JETSET_ROOT, JETSET_MAX_EVENTS)):
        for split in ("train", "val", "test"):
            splits[f"{dataset_name}_{split}"] = (os.path.join(root, "splits", split), "*.h5", max_events)
    # synthetic splits, e.g. synth_shapes_train
    for version in SYNTHETIC_VERSIONS:
        for split in ("train", "val", "test"):
            folder = os.path.join(SYNTHETIC_ROOT, version, "splits", split)
            splits[f"synth_{version}_{split}"] = (folder, "*.h5", SYNTHETIC_MAX_EVENTS)

    if split_name not in splits:
        raise KeyError(f"unknown split {split_name}; have: {', '.join(splits)}")
    folder = splits[split_name][0]
    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"{folder} does not exist (for jetnet/qm9/jetset splits run scripts/prepare_data.py first)")
    return splits[split_name]


def dataset_root(dataset_name):
    """
    Folder of a dataset's raw files.

    :param dataset_name: jetclass, jetnet, qm9, jetset or synth_<version>
    :return: path
    """
    roots = {"jetclass": JETCLASS_ROOT, "jetnet": JETNET_ROOT, "qm9": QM9_ROOT, "jetset": JETSET_ROOT}
    for version in SYNTHETIC_VERSIONS:
        roots["synth_" + version] = os.path.join(SYNTHETIC_ROOT, version)
    if dataset_name not in roots:
        raise KeyError(f"unknown dataset {dataset_name}; have: {', '.join(roots)}")
    return roots[dataset_name]


def radius_folder(radius):
    """
    Cache folder name for a radius graph, e.g. r0.1 or r1.8.

    :param radius: graph radius
    :return: folder name
    """
    # :g writes 0.1 as "0.1" and 1.0 as "1"
    return f"r{float(radius):g}"


def graph_folder(radius=None, graph_type="radius", k=None, kt=None):
    """
    Cache folder name for one graph: r<radius>, knn<k>, complete, or a kt name.

    :param radius: graph radius (radius graphs)
    :param graph_type: radius, knn, complete or kt
    :param k: number of neighbors (kNN graphs)
    :param kt: settings of a kT graph (kt graphs)
    :return: folder name
    """
    if graph_type == "knn":
        if k is None:
            raise ValueError("a kNN cache folder needs k")
        return f"knn{int(k)}"
    if graph_type == "complete":
        return "complete"
    if graph_type == "kt":
        from .geometry.numpy_ref import construction_name
        return construction_name({"graph": "kt", **(kt or {})})
    if graph_type != "radius":
        raise ValueError(f"no cache layout for graph_type {graph_type!r}")

    return radius_folder(radius)


def cache_dir(split_name, radius=None, graph_type="radius", k=None, kt=None):
    """
    Cache folder for one split and graph.

    :param split_name: e.g. train, example_val or qm9_train
    :param radius: graph radius. None (with a radius graph) gives the older layout with no graph folder
    :param graph_type: radius, knn, complete or kt
    :param k: number of neighbors (kNN graphs)
    :param kt: settings of a kT graph (kt graphs)
    :return: path
    """
    if radius is None and graph_type == "radius":
        return os.path.join(CACHE_ROOT, split_name)
    return os.path.join(CACHE_ROOT, split_name, graph_folder(radius, graph_type, k, kt))


def cache_files(split_name, radius=None, graph_type="radius", k=None, kt=None):
    """
    Sorted curvature files of one split and graph.

    For radius graphs, if the graph folder has no files, the older layout
    <CACHE_ROOT>/<split>/*.h5 is read instead. The dataset still checks the graph saved in each file.

    :param split_name: split name from the data section of the config
    :param radius: graph radius. None reads the older layout
    :param graph_type: radius, knn, complete or kt
    :param k: number of neighbors (kNN graphs)
    :param kt: settings of a kT graph (kt graphs)
    :return: sorted list of .h5 paths
    """
    # folders to try, in order
    folders = []
    if graph_type in ("knn", "complete", "kt"):
        folders.append(cache_dir(split_name, radius, graph_type, k, kt))
    else:
        if radius is not None:
            folders.append(cache_dir(split_name, radius))
        folders.append(cache_dir(split_name))
    for folder in folders:
        files = sorted(glob.glob(os.path.join(folder, "*.h5")))
        if files:
            return files
    raise FileNotFoundError(f"no curvature files in {' or '.join(folders)}; build them first")


def run_dir(experiment_name):
    """
    Run folder of an experiment.

    :param experiment_name: name of a block in configs/experiments.yaml
    :return: path
    """
    return os.path.join(RUNS_ROOT, experiment_name)


def results_file(file_name):
    """
    Path of a file in RESULTS_ROOT. Makes the folder if needed.

    :param file_name: name of the file
    :return: path
    """
    os.makedirs(RESULTS_ROOT, exist_ok=True)
    return os.path.join(RESULTS_ROOT, file_name)


def make_output_dirs():
    """
    Make CACHE_ROOT, RUNS_ROOT and RESULTS_ROOT if they do not exist.
    """
    for folder in (CACHE_ROOT, RUNS_ROOT, RESULTS_ROOT):
        os.makedirs(folder, exist_ok=True)


def source_for_cache(source_path):
    """
    A short form of a source path that still works after the data moves.

    A file under JETCLASS_ROOT is saved relative to that folder. A file under
    another dataset folder is saved as "<dataset>:<relative path>". Anything else is saved as a full path.

    :param source_path: path of a source file
    :return: the text to save in the curvature file
    """
    absolute_path = os.path.abspath(source_path)
    jetclass_root = os.path.abspath(JETCLASS_ROOT)
    if absolute_path.startswith(jetclass_root + os.sep):
        return os.path.relpath(absolute_path, jetclass_root)
    for dataset_name in ("jetnet", "qm9", "jetset", *("synth_" + v for v in SYNTHETIC_VERSIONS)):
        root = os.path.abspath(dataset_root(dataset_name))
        if absolute_path.startswith(root + os.sep):
            return dataset_name + ":" + os.path.relpath(absolute_path, root)
    return absolute_path


def source_from_cache(stored_path):
    """
    Turn a saved source path (from source_for_cache) back into a path on this machine.

    :param stored_path: the file's source attribute
    :return: path of the source file
    """
    if os.path.isabs(stored_path):
        return stored_path
    for dataset_name in ("jetnet", "qm9", "jetset", *("synth_" + v for v in SYNTHETIC_VERSIONS)):
        prefix = dataset_name + ":"
        if stored_path.startswith(prefix):
            return os.path.join(dataset_root(dataset_name), stored_path[len(prefix):])
    # no prefix means a JetClass file
    return os.path.join(JETCLASS_ROOT, stored_path)


def print_paths():
    """
    Print every path with "ok" or "MISSING".
    """
    names = ["REPO_ROOT", "JETCLASS_ROOT", "TRAIN_DIR", "VAL_DIR", "TEST_DIR", "EXAMPLE_TRAIN_DIR", "EXAMPLE_VAL_DIR",
             "EXAMPLE_TEST_DIR",
             "EXAMPLE_FILE", "DIAGNOSTIC_DIR", "JETNET_ROOT", "QM9_ROOT", "JETSET_ROOT",
             "CACHE_ROOT", "RUNS_ROOT", "RESULTS_ROOT", "CONFIG_DIR", "SYNTHETIC_ROOT"]
    for name in names:
        path = globals()[name]
        if os.path.exists(path):
            status = "ok"
        else:
            status = "MISSING"
        print(f"{status:9s}{name:19s}{path}")


if __name__ == "__main__":
    print_paths()