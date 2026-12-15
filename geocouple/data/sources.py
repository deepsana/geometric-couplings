
import os

import h5py
import uproot

from . import jetclass, jetnet, jetset, qm9, synthetic


def dataset_of(path):
    """
    Which dataset a source file belongs to

    :param path: source file
    :return: jetclass, jetnet, qm9 or jetset
    """
    if path.endswith(".root"):
        return "jetclass"
    with h5py.File(path, "r") as handle:
        if "dataset" not in handle.attrs:
            raise ValueError(f"{path} has no 'dataset' attribute; is it a prepared split file?")
        return str(handle.attrs["dataset"])


def count_entries(path):
    """
    Number of rows (jets or molecules) in a source file

    :param path: source file
    :return: int
    """
    name = dataset_of(path)
    if name == "jetclass":
        with uproot.open(path) as root_file:
            return int(root_file["tree"].num_entries)
    if name == "jetnet":
        return jetnet.count_entries(path)
    if name == "qm9":
        return qm9.count_entries(path)
    if name == "jetset":
        return jetset.count_entries(path)
    if name.startswith("synth_"):
        return synthetic.count_entries(path)
    raise ValueError(name)


def read_source(path, entries, target=None):
    """
    Read chosen rows of a source file as model inputs

    :param path: source file
    :param entries: sorted array of row numbers
    :param target: regression target for QM9 (ignored by the others)
    :return: dict of arrays, see the module docstring
    """
    name = dataset_of(path)
    if name == "jetclass":
        return jetclass.read_entries(path, entries)
    if name == "jetnet":
        return jetnet.read_entries(path, entries)
    if name == "qm9":
        if target is None:
            target = qm9.TARGET_NAMES[qm9.TARGET_NAMES.index("gap")]
        return qm9.read_entries(path, entries, target)
    if name == "jetset":
        return jetset.read_entries(path, entries)
    if name.startswith("synth_"):
        return synthetic.read_entries(path, entries)
    raise ValueError(name)


def max_particles_of(path):
    """
    Number of particle slots per row in a source file

    :param path: source file
    :return: int
    """
    if path.endswith(".root"):
        return jetclass.MAX_PARTICLES
    with h5py.File(path, "r") as handle:
        return int(handle.attrs["max_particles"])


def list_source_files(folder, pattern):
    """
    Sorted source files of a split folder

    :param folder: folder of the split
    :param pattern: glob pattern, for example *.root or *.h5
    :return: list of paths
    """
    return jetclass.list_root_files(folder, pattern)


def short_name(path):
    """
    Name of the curvature file that belongs to a source file

    :param path: source file
    :return: file name without folder, ending in .h5
    """
    return os.path.splitext(os.path.basename(path))[0] + ".h5"
