
import glob
import os
import awkward as ak
import numpy as np
import uproot

CLASS_NAMES = ["QCD", "Hbb", "Hcc", "Hgg", "H4q", "Hqql", "Zqq", "Wqq", "Tbqq", "Tbl"]
LABEL_BRANCHES = []
for class_name in CLASS_NAMES:
    LABEL_BRANCHES.append("label_" + class_name)

FEATURE_NAMES = ["part_pt_log", "part_e_log", "part_logptrel", "part_logerel", "part_deltaR",
                     "part_charge", "part_isChargedHadron", "part_isNeutralHadron", "part_isPhoton",
                     "part_isElectron", "part_isMuon",
                     "part_d0", "part_d0err", "part_dz", "part_dzerr",
                     "part_deta", "part_dphi"]
VECTOR_NAMES = ["part_px", "part_py", "part_pz", "part_energy"]
POINT_NAMES = ["part_deta", "part_dphi"]
MAX_PARTICLES = 128


#Following -----feature enginerring and normalzation based on
#https://github.com/jet-universe/particle_transformer/blob/main/notebooks/JetClass101.ipynb



def clip_jagged(values, low, high):
    """
    Clip an awkward array, which may be jagged, to the range [low, high]

    :param values: awkward array to clip.
    :param low: lower bound.
    :param high: upper bound.
    :return: the clipped array, with the same structure as ``values``.
    """
    try:
        return np.clip(values, low, high)
    except ValueError:
        flat_clipped = np.clip(ak.flatten(values), low, high)
        return ak.unflatten(flat_clipped, ak.num(values))


def pad_array(values, max_length, fill_value=0.0, dtype="float32"):
    """
    Pad or cut every jet to ``max_length`` particles and convert to numpy

    :param values: jagged awkward array with one list per jet.
    :param max_length: number of particles to keep per jet.
    :param fill_value: value used for the padding.
    :param dtype: dtype of the returned array.
    :return: numpy array of shape (number of jets, max_length).
    """
    padded = ak.pad_none(values, max_length, clip=True)
    padded = ak.fill_none(padded, fill_value)
    return ak.to_numpy(ak.values_astype(padded, dtype))


def stack_padded(arrays, branch_names, axis):
    """
    Pad each named branch and stack them along ``axis``

    :param arrays: awkward record array of jets.
    :param branch_names: names of the branches to stack.
    :param axis: axis of the new stacked dimension.
    :return: numpy float32 array.
    """
    padded_list = []
    for name in branch_names:
        padded_list.append(pad_array(arrays[name], MAX_PARTICLES))
    return np.stack(padded_list, axis=axis)


def build_features_and_labels(tree, transform_features=True, max_events=None, entry_start=None):
    """
    Compute the ParT input arrays for a range of jets in a JetClass tree

    :param tree: uproot tree named "tree" from a JetClass file.
    :param transform_features: if True, standardize features as ParT does.
    :param max_events: entry to stop reading at (None reads to the end).
    :param entry_start: entry to start reading from (None starts at 0).
    :return: dict with "features", "vectors", "points", "mask" and "label" arrays.
    """
    arrays = tree.arrays(filter_name=["part_*", "jet_pt", "jet_energy", "label_*"], entry_start=entry_start, entry_stop=max_events)

    arrays["part_mask"] = ak.ones_like(arrays["part_energy"])
    arrays["part_pt"] = np.hypot(arrays["part_px"], arrays["part_py"])
    arrays["part_pt_log"] = np.log(arrays["part_pt"])
    arrays["part_e_log"] = np.log(arrays["part_energy"])
    arrays["part_logptrel"] = np.log(arrays["part_pt"] / arrays["jet_pt"])
    arrays["part_logerel"] = np.log(arrays["part_energy"] / arrays["jet_energy"])
    arrays["part_deltaR"] = np.hypot(arrays["part_deta"], arrays["part_dphi"])
    arrays["part_d0"] = np.tanh(arrays["part_d0val"])
    arrays["part_dz"] = np.tanh(arrays["part_dzval"])

    if transform_features:
        arrays["part_pt_log"] = (arrays["part_pt_log"] - 1.7) * 0.7
        arrays["part_e_log"] = (arrays["part_e_log"] - 2.0) * 0.7
        arrays["part_logptrel"] = (arrays["part_logptrel"] - (-4.7)) * 0.7
        arrays["part_logerel"] = (arrays["part_logerel"] - (-4.7)) * 0.7
        arrays["part_deltaR"] = (arrays["part_deltaR"] - 0.2) * 4.0
        arrays["part_d0err"] = clip_jagged(arrays["part_d0err"], 0, 1)
        arrays["part_dzerr"] = clip_jagged(arrays["part_dzerr"], 0, 1)

    one_hot_columns = []
    for name in LABEL_BRANCHES:
        one_hot_columns.append(ak.to_numpy(arrays[name]).astype(np.int64))
    one_hot = np.stack(one_hot_columns, axis=1)

    return {
        "features": stack_padded(arrays, FEATURE_NAMES, axis=1),
        "vectors": stack_padded(arrays, VECTOR_NAMES, axis=1),
        "points": stack_padded(arrays, POINT_NAMES, axis=2),
        "mask": pad_array(arrays["part_mask"], MAX_PARTICLES, dtype="bool"),
        "label": one_hot.argmax(1),
    }


def load_root(path, transform_features=True, max_events=None, spread=False, n_blocks=10):
    """
    Read one JetClass .root file

    By default, read the first ``max_events`` jets
    With ``spread=True``, read ``n_blocks`` evenly spaced blocks instead since
    JetClass_example_100k.root is sorted by class

    :param path: path to the .root file.
    :param transform_features: if True, standardize features as ParT does.
    :param max_events: number of jets to read (None reads all of them).
    :param spread: if True, read evenly spaced blocks instead of the first jets.
    :param n_blocks: number of blocks used when ``spread`` is True.
    :return: dict of arrays, see the module docstring.
    """
    with uproot.open(path) as root_file:
        tree = root_file["tree"]
        total_jets = tree.num_entries

        # Decide where to start reading file from
        read_from_start = False
        if not spread:
            read_from_start = True  # spreading was not asked for
        elif max_events is None:
            read_from_start = True # we want every jet anyway
        elif max_events >= total_jets:
            read_from_start = True # we want every jet anyway

        if read_from_start:
            return build_features_and_labels(tree, transform_features, max_events)

        # else  split the jets we want into blocks
        # each block has this many jets (at least 1)
        jets_per_block = max(1, max_events // n_blocks)

        # Pick evenly spaced starting points. The last block starts at
        # total_jets - jets_per_block so it does not run past the end
        last_start = total_jets - jets_per_block
        block_starts = np.linspace(0, last_start, n_blocks).astype(int)

        blocks = []
        for start in block_starts:
            start = int(start)
            stop = start + jets_per_block
            block = build_features_and_labels(tree, transform_features, stop, entry_start=start)
            blocks.append(block)

    #  puting blocks together
    # ("features", "vectors", "points", "mask", "label")
    combined = {}
    for key in blocks[0]:
        pieces = []
        for block in blocks:
            pieces.append(block[key])
        combined[key] = np.concatenate(pieces)
    return combined



def read_entries(path, entries, transform_features=True):
    """
    Read only the chosen entries (jets) of one JetClass .root file

    Entries that are next to each other are read together in one go,
    so reading a solid range like 5, 6, 7, 8 costs only one read.

    :param path: path to the .root file
    :param entries: sorted array of entry numbers
    :param transform_features: if True, standardize features as ParT does
    :return: dict of arrays (see the module docstring), one row per entry, in order
    """
    # grouping the entries into runs of neighbors
    # Example: entries [3, 4, 5, 9, 10] become the runs (3, 6) and (9, 11)
    # Each run is (start, stop), and stop is not included, like range()
    runs = []
    run_start = int(entries[0])
    previous = run_start
    for entry in entries[1:]:
        entry = int(entry)
        if entry != previous + 1:
            runs.append((run_start, previous + 1))
            run_start = entry
        previous = entry
    runs.append((run_start, previous + 1))

    pieces = []
    with uproot.open(path) as root_file:
        tree = root_file["tree"]
        for start, stop in runs:
            piece = build_features_and_labels(tree, transform_features, stop, entry_start=start)
            pieces.append(piece)

    #if there was only one run, we are done.
    if len(pieces) == 1:
        return pieces[0]

    # else glue the pieces together, one key at a time
    combined = {}
    for key in pieces[0]:
        arrays = []
        for piece in pieces:
            arrays.append(piece[key])
        combined[key] = np.concatenate(arrays)
    return combined



def list_root_files(path_or_dir, pattern="*.root"):
    """
    List the .root files

    :param path_or_dir: a directory, a file path, or a glob pattern
    :param pattern: file pattern used when ``path_or_dir`` is a directory
    :return: sorted list of file paths.
    """
    if os.path.isdir(path_or_dir):
        files = sorted(glob.glob(os.path.join(path_or_dir, pattern)))
        if not files:
            raise FileNotFoundError(f"no {pattern} under {path_or_dir}")
        return files
    if os.path.isfile(path_or_dir):
        return [path_or_dir]
    files = sorted(glob.glob(path_or_dir))
    if not files:
        raise FileNotFoundError(path_or_dir)
    return files
