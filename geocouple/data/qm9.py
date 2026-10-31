import os
import zipfile
import h5py
import numpy as np
from .jetnet import download_file

# biggest molecule in QM9 has 29 atoms
MAX_PARTICLES = 29

# Element symbol -> atomic number
ELEMENTS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}

# order of the one-hot element features: [is_H, is_C, is_N, is_O, is_F]
ONE_HOT_Z = [1, 6, 7, 8, 9]

#  15 targets-- in the order we store them
TARGET_NAMES = ["A", "B", "C", "mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "U0", "U", "H", "G", "Cv"]

#  column names used for those same targets inside gdb9.sdf.csv (same order)
CSV_COLUMNS = ["A", "B", "C", "mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "u0", "u298", "h298", "g298", "cv"]

# Handy to convert the energy targets--  Not used in this file
HARTREE_TO_EV = 27.211386246

# Where to download the raw files from.
ZIP_URL = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip"
UNCHARACTERIZED_URL = "https://ndownloader.figshare.com/files/3195404"

# Where the raw files already live on our machine.
# (The functions below build their own paths from the `root` argument;
# these are just written down here so we know where they are.)
SDF_PATH = "/media/mule/scratch/dshahi/qm9/qm9/gdb9.sdf"
UNCHARACTERIZED_PATH = "/media/mule/scratch/dshahi/qm9/uncharacterized.txt"

# How we split the data.
SPLIT_SEED = 42
N_TRAIN = 110000
N_VAL = 10000


def download(root):
    """
    Download the raw QM9 files (if we don't have them yet) and unzip them.

    Everything goes into <root>/raw.

    :param root: the QM9 folder
    :return: (path to gdb9.sdf, path to gdb9.sdf.csv, path to uncharacterized.txt)
    """
    raw = os.path.join(root, "raw")
    os.makedirs(raw, exist_ok=True)

    sdf_path = os.path.join(raw, "gdb9.sdf")
    csv_path = os.path.join(raw, "gdb9.sdf.csv")

    # Only download + unzip if one of the two files is missing.
    if not (os.path.isfile(sdf_path) and os.path.isfile(csv_path)):
        zip_path = download_file(ZIP_URL, os.path.join(raw, "qm9.zip"))
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(raw)

    # This one is a plain text file, nothing to unzip.
    skip_path = download_file(UNCHARACTERIZED_URL, os.path.join(raw, "uncharacterized.txt"))

    return sdf_path, csv_path, skip_path



def parse_molblock(lines):
    """
    Read one molecule from an SDF file.

    An SDF file is just a bunch of "mol blocks" one after another, separated by
    a line that says "$$$$". One mol block (the V2000 format) looks like this:

        line 0               the molecule name, e.g. "gdb_17"
        lines 1 and 2        stuff we don't care about
        line 3               the "counts" line: first 3 characters = number of atoms,
                             next 3 characters = number of bonds
        next n_atoms lines   one atom per line:  x  y  z  element  (plus stuff we ignore)
        next n_bonds lines   one bond per line:  atom1 atom2  (1-based, 3 characters each)

    :param lines: the lines of one mol block (without the "$$$$" line)
    :return: a dict with
             "name"   the molecule name (str)
             "Z"      atomic number of each atom, shape (n_atoms,), int8
             "pos"    x/y/z of each atom, shape (n_atoms, 3), float32
             "bonds"  a list of (i, j) pairs with i < j, using 0-based atom indexes
    """
    name = lines[0].strip()

    # The counts line uses fixed-width columns so we slice by character position.
    counts_line = lines[3]
    n_atoms = int(counts_line[0:3])
    n_bonds = int(counts_line[3:6])

    # Read the atoms.
    atomic_numbers = np.zeros(n_atoms, np.int8)
    positions = np.zeros((n_atoms, 3), np.float32)
    for i in range(n_atoms):
        parts = lines[4 + i].split() # e.g. ["0.0", "1.2", "-0.5", "C", ...]
        x = float(parts[0])
        y = float(parts[1])
        z = float(parts[2])
        positions[i] = [x, y, z]
        atomic_numbers[i] = ELEMENTS[parts[3]]

    # Read the bonds. The file numbers atoms starting at 1, we want 0, so subtract 1.
    bonds = []
    first_bond_line = 4 + n_atoms
    for k in range(n_bonds):
        line = lines[first_bond_line + k]
        a = int(line[0:3]) - 1
        b = int(line[3:6]) - 1
        # Always store the smaller index first so (2, 5) and (5, 2) look the same.
        bonds.append((min(a, b), max(a, b)))

    return {"name": name, "Z": atomic_numbers, "pos": positions, "bonds": bonds}


def read_sdf(sdf_path):
    """
    Read every molecule in gdb9.sdf, in the order they appear in the file.

    :param sdf_path: path to gdb9.sdf
    :return: a list of dicts, one per molecule (see parse_molblock for what's inside)
    """
    molecules = []
    current_block = []   # the lines of the molecule we are currently reading

    with open(sdf_path) as handle:
        for line in handle:
            if line.startswith("$$$$"):
                # End of a molecule: parse what we collected and start fresh.
                molecules.append(parse_molblock(current_block))
                current_block = []
            else:
                current_block.append(line.rstrip("\n"))

    return molecules


def read_target_ids(csv_path):
    """
    Read the "mol_id" column of gdb9.sdf.csv (values like "gdb_1", "gdb_2", ...).

    We use this to double-check that row i of the csv really belongs to
    molecule i of the sdf. Some versions of the csv don't have this column,
    in which case we return None.

    :param csv_path: path to gdb9.sdf.csv
    :return: a list of str, one per row, or None if there is no mol_id column
    """
    with open(csv_path) as handle:
        header = handle.readline().strip().split(",")
        if "mol_id" not in header:
            return None
        column = header.index("mol_id")

        ids = []
        for line in handle:
            if line.strip():                 # skip blank lines
                parts = line.strip().split(",")
                ids.append(parts[column])

    return ids


def read_targets(csv_path):
    """
    Read the 15 targets of every molecule from gdb9.sdf.csv.

    :param csv_path: path to gdb9.sdf.csv
    :return: numpy array of shape (number of molecules, 15) float64 columns in TARGET_NAMES order
    """
    with open(csv_path) as handle:
        header = handle.readline().strip().split(",")

        # Figure out which column number each target lives in.
        columns = []
        for name in CSV_COLUMNS:
            columns.append(header.index(name))

        # Read one row per molecule, pulling out just the 15 columns we want.
        rows = []
        for line in handle:
            parts = line.strip().split(",")
            row = []
            for column in columns:
                row.append(float(parts[column]))
            rows.append(row)

    return np.array(rows, dtype=np.float64)


def read_uncharacterized(path):
    """
    Read the list of "bad" molecules we should skip.

    uncharacterized.txt has some header text, then one molecule per line where
    the first thing on the line is the molecule's number (1-based).

    :param path: path to uncharacterized.txt
    :return: a set of ints (the 1-based molecule numbers to skip)
    """
    skip = set()
    with open(path) as handle:
        for line in handle:
            parts = line.split()
            # Only lines that start with a number are molecule lines.
            if parts and parts[0].isdigit():
                skip.add(int(parts[0]))
    return skip




def pad_molecules(molecules):
    """
    Turn a list of parsed molecules into big padded numpy arrays.

    Molecules have different numbers of atoms, but a numpy array needs every
    row to be the same size. So we make room for MAX_PARTICLES (29) atoms per
    molecule and leave the unused slots as zeros. The "mask" array tells you
    which slots are real atoms.

    :param molecules: list of dicts from parse_molblock
    :return: dict with
             "pos"     (N, 29, 3)  float32
             "Z"       (N, 29)     int8
             "mask"    (N, 29)     bool
             "bond"    (N, 29, 29) bool
             "gdb_id"  (N,)        int64
    """
    n = len(molecules)
    pos = np.zeros((n, MAX_PARTICLES, 3), np.float32)
    atomic_numbers = np.zeros((n, MAX_PARTICLES), np.int8)
    mask = np.zeros((n, MAX_PARTICLES), bool)
    bond = np.zeros((n, MAX_PARTICLES, MAX_PARTICLES), bool)
    gdb_id = np.zeros(n, np.int64)

    for row, molecule in enumerate(molecules):
        n_atoms = len(molecule["Z"])

        # Copy the real atoms into the first n_atoms slots. The rest stay 0.
        pos[row, :n_atoms] = molecule["pos"]
        atomic_numbers[row, :n_atoms] = molecule["Z"]
        mask[row, :n_atoms] = True

        # Mark bonds in both directions so the matrix is symmetric.
        for a, b in molecule["bonds"]:
            bond[row, a, b] = True
            bond[row, b, a] = True

        # The name looks like "gdb_123"; we just want the 123.
        gdb_id[row] = int(molecule["name"].split("_")[-1])

    return {"pos": pos, "Z": atomic_numbers, "mask": mask, "bond": bond, "gdb_id": gdb_id}


def prepare_splits(root, download_missing=True, overwrite=False):
    """
    Build the train / val / test .h5 files.

    Steps:
      1. Find (or download) the raw files.
      2. Read all molecules and all targets, and check they line up.
      3. Drop the bad molecules listed in uncharacterized.txt.
      4. Shuffle with a fixed seed and cut into train / val / test.
      5. Pad each piece into arrays and save it as <root>/splits/<split>/qm9.h5.

    :param root: the QM9 folder
    :param download_missing: if True, download the raw files when they are missing
    :param overwrite: if True, rebuild split files even if they already exist
    :return: list of the three output file paths
    """
    out_paths = {}
    for split in ("train", "val", "test"):
        out_paths[split] = os.path.join(root, "splits", split, "qm9.h5")

    # If all three already exist and we're not forcing a rebuild, we're done.
    all_there = True
    for path in out_paths.values():
        if not os.path.exists(path):
            all_there = False
    if all_there and not overwrite:
        return list(out_paths.values())

    #  find the raw files
    raw = os.path.join(root, "raw")
    sdf_path = os.path.join(raw, "gdb9.sdf")
    csv_path = os.path.join(raw, "gdb9.sdf.csv")
    skip_path = os.path.join(raw, "uncharacterized.txt")
    if download_missing:
        sdf_path, csv_path, skip_path = download(root)
    for path in (sdf_path, csv_path, skip_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} is missing; call download({root!r})")

    # read everything and sanity check
    molecules = read_sdf(sdf_path)
    targets = read_targets(csv_path)
    if len(targets) != len(molecules):
        raise ValueError(f"{len(molecules)} molecules in the sdf but {len(targets)} rows in the csv")

    # The sdf and the csv are matched up by row order (row i goes with molecule i).
    # If the csv has molecule ids, make sure they really do match.
    ids = read_target_ids(csv_path)
    if ids is not None:
        mismatches = 0
        for index in range(len(molecules)):
            if molecules[index]["name"].strip() != ids[index].strip():
                mismatches += 1
        if mismatches:
            raise ValueError(f"{mismatches} molecules where the sdf name and the csv mol_id disagree; the row orders differ")
        print(f"  sdf names and csv mol_id agree for all {len(molecules)} molecules")

    #:drop the bad molecules
    skip = read_uncharacterized(skip_path)
    kept = []
    for index, molecule in enumerate(molecules):
        # uncharacterized.txt uses 1-based numbers and our list is 0-based, so add 1.
        if index + 1 in skip:
            continue
        # Should never happen in QM9, but just in case.
        if len(molecule["Z"]) > MAX_PARTICLES:
            continue
        kept.append(index)
    kept = np.array(kept)
    print(f"{len(molecules)} molecules, {len(skip)} uncharacterized dropped, {len(kept)} kept", flush=True)

    # shuffle and split
    # Same seed every time -> same split every time.
    rng = np.random.default_rng(SPLIT_SEED)
    order = kept[rng.permutation(len(kept))]
    chosen = {
        "train": np.sort(order[:N_TRAIN]),
        "val": np.sort(order[N_TRAIN:N_TRAIN + N_VAL]),
        "test": np.sort(order[N_TRAIN + N_VAL:]),
    }

    for split, index in chosen.items():
        out_path = out_paths[split]
        if os.path.exists(out_path) and not overwrite:
            continue

        subset = []
        for i in index:
            subset.append(molecules[i])
        arrays = pad_molecules(subset)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)

        temp_path = out_path + ".tmp"
        with h5py.File(temp_path, "w") as out:
            out.create_dataset("pos", data=arrays["pos"])
            out.create_dataset("Z", data=arrays["Z"])
            out.create_dataset("mask", data=arrays["mask"])
            out.create_dataset("bond", data=arrays["bond"], compression="gzip")
            out.create_dataset("targets", data=targets[index])
            out.create_dataset("gdb_id", data=arrays["gdb_id"])
            out.attrs["dataset"] = "qm9"
            out.attrs["split"] = split
            out.attrs["target_names"] = TARGET_NAMES
            out.attrs["max_particles"] = MAX_PARTICLES
        os.replace(temp_path, out_path)
        print(f"wrote {out_path}: {len(index)} molecules", flush=True)

    return list(out_paths.values())


def build_features(pos, atomic_numbers, mask):
    """
    Turn stored molecules into the arrays the model takes as input.

    For each atom we build 8 features:
        3 numbers:  its position minus the centre (average position) of the molecule
        5 numbers:  one-hot of the element, in ONE_HOT_Z order [H, C, N, O, F]

    :param pos: (N, 29, 3) atom positions
    :param atomic_numbers: (N, 29) atomic numbers
    :param mask: (N, 29) bool, True where there is a real atom
    :return: dict with
             "features"  (N, 8, 29) float32   the 8 features per atom (feature axis comes before atom axis)
             "vectors"   (N, 4, 29) float32   all zeros (the model expects this slot, atoms don't use it)
             "points"    (N, 29, 3) float32   the centred positions, used to build the neighbour graph
             "mask"      (N, 29)    bool      the same mask we were given
    """
    #Center each molecule
    # Number of real atoms per molecule, shape (N, 1). The max(..., 1) avoids
    # dividing by zero if a molecule somehow has no atoms.
    n_atoms = np.maximum(mask.sum(1, keepdims=True), 1)

    # Average position of the real atoms, shape (N, 1, 3)
    # Multiplying by the mask zeros out the padding so it doesn't count
    centroid = (pos * mask[:, :, None]).sum(1, keepdims=True) / n_atoms[:, :, None]

    # Shift every atom so the molecule's centre is at (0, 0, 0). Padding stays 0.
    centered = (pos - centroid) * mask[:, :, None]

    # One-hot element features
    # one_hot[k] is (N, 29) and is 1.0 where the atom is element ONE_HOT_Z[k].
    one_hot = []
    for z in ONE_HOT_Z:
        one_hot.append((atomic_numbers == z).astype(np.float32))
    one_hot = np.stack(one_hot, axis=1)   # (N, 5, 29)


    # The model wants (N, features, atoms) so swap the last two axes of
    # centered to get (N, 3, 29), then stack the 3 position rows on top of
    # the 5 one-hot rows.
    xyz = centered.transpose(0, 2, 1)  # (N, 3, 29)
    features = np.concatenate([xyz, one_hot], axis=1).astype(np.float32)  # (N, 8, 29)
    features = features * mask[:, None, :]   # make sure padding atoms are all zero

    vectors = np.zeros((len(pos), 4, pos.shape[1]), np.float32)

    return {"features": features, "vectors": vectors, "points": centered.astype(np.float32), "mask": mask}


def target_index(target):
    """
    Which column of the targets array a target lives in.

    :param target: a name from TARGET_NAMES, e.g. "gap"
    :return: int, the column number
    """
    if target not in TARGET_NAMES:
        raise KeyError(f"unknown QM9 target {target!r}; have: {', '.join(TARGET_NAMES)}")
    return TARGET_NAMES.index(target)


def read_entries(path, entries, target="gap"):
    """
    Load some molecules from a split file and turn them into model inputs.

    :param path: <root>/splits/<split>/qm9.h5
    :param entries: sorted array of row numbers to read (h5py needs them sorted)
    :param target: which of the 15 targets to use as the label
    :return: dict with everything build_features returns, plus
             "label"  (N,)         float32  the chosen target for each molecule
             "bond"   (N, 29, 29)  bool     the true bonds
    """
    entries = np.asarray(entries, dtype=np.int64)
    column = target_index(target)

    with h5py.File(path, "r") as handle:
        pos = handle["pos"][entries]
        atomic_numbers = handle["Z"][entries]
        mask = handle["mask"][entries].astype(bool)
        bond = handle["bond"][entries].astype(bool)
        label = handle["targets"][entries, column].astype(np.float32)

    arrays = build_features(pos, atomic_numbers, mask)
    arrays["label"] = label
    arrays["bond"] = bond
    return arrays


def count_entries(path):
    """
    How many molecules are in a split file.

    :param path: a split file
    :return: int
    """
    with h5py.File(path, "r") as handle:
        return int(handle["pos"].shape[0])


def target_stats(paths, target, max_rows=None):
    """
    Mean and standard deviation of one target across some split files.

    We train the model on (target - mean) / std so the numbers are nicely
    scaled, then undo that when reporting errors so they're in the original units.

    :param paths: list of split files
    :param target: a name from TARGET_NAMES
    :param max_rows: only look at the first max_rows molecules of each file (None = all of them)
    :return: (mean, std) as plain floats
    """
    column = target_index(target)

    values = []
    for path in paths:
        with h5py.File(path, "r") as handle:
            column_values = handle["targets"][:, column]
        if max_rows is not None:
            column_values = column_values[:max_rows]
        values.append(column_values)
    values = np.concatenate(values)

    std = float(values.std())
    if std < 1e-12:
        # A constant target can't be standardized (we'd divide by zero)
        raise ValueError(f"target {target} is constant")
    return float(values.mean()), std
