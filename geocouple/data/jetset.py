import os

import h5py
import numpy as np

# Names of two tables inside a raw file
JET_GROUP = "jets"
TRACK_GROUP = "tracks"

# Columns we read from jets table
JET_FIELDS = ["pt", "eta", "phi"]
JET_LABEL_FIELD = "HadronConeExclTruthLabelID"

# Columns we read from the tracks table. The order here is the order of the
# last axis of the "tracks" array in the prepared files.
TRACK_FIELDS = ["deta", "dphi", "pt", "ptfrac", "d0", "z0SinTheta", "lifetimeSignedD0Significance", "lifetimeSignedD0", "lifetimeSignedZ0SinTheta"]
TRACK_VALID_FIELD = "valid"
TRACK_ORIGIN_FIELD = "ftagTruthOriginLabel"
TRACK_VERTEX_FIELD = "ftagTruthVertexIndex"

# raw file labels jets with the numbers 0, 4, 5, 15. We turn those into class numbers 0, 1, 2, 3
LABEL_IDS = {0: 0, 4: 1, 5: 2, 15: 3}   # HadronConeExclTruthLabelID -> class index
CLASS_NAMES = ["light", "c", "b", "tau"]

# Name of each track origin -- the position in the list is the origin number
ORIGIN_NAMES = ["pileup", "fake", "prompt", "from_b", "from_b_to_c", "from_c", "from_tau", "other_secondary"]

# a jet needs at least this many valid tracks to be kept
MIN_TRACKS = 3

# raw file of each split
RAW_FILES = {"train": "mc-flavtag-ttbar-small-train.h5","val": "mc-flavtag-ttbar-small-valid.h5", "test": "mc-flavtag-ttbar-small-test.h5"}

# jets we read from a raw file at a time
CHUNK_JETS = 200_000


def check_fields(table, fields, what):
    """
    Make sure a table has all the columns we need. If not, raise a clear error.

    :param table: structured numpy array or h5py dataset
    :param fields: column names that must exist
    :param what: a word for the table, used in the error message
    """
    names = table.dtype.names

    # Collect the columns that are not there.
    missing = []
    for field in fields:
        if field not in names:
            missing.append(field)

    if missing:
        raise KeyError(f"{what} lacks {missing}; it has {list(names)}. Edit the field constants in data/jetset.py")


def tracks_to_front(table, valid):
    """
    In every jet, move the valid tracks to the front. They keep their order.

    :param table: (N, P) structured array of tracks
    :param valid: (N, P) bool, True where the track is valid
    :return: tuple (reordered table, reordered valid)
    """
    not_valid = ~valid

    # argsort gives the order that would sort each row. When sorting
    # True/False values, False comes first. Valid tracks have
    # not_valid = False, so they end up at the front. kind="stable" means
    # items that are equal keep their original order.
    order = np.argsort(not_valid, axis=1, kind="stable")

    # Reorder both arrays the same way.
    ordered_table = np.take_along_axis(table, order, axis=1)
    ordered_valid = np.take_along_axis(valid, order, axis=1)
    return ordered_table, ordered_valid


def convert_chunk(jets, tracks, first_row):
    """
    Turn one chunk of raw jets into the arrays that go in the split file.

    :param jets: structured array of jets, shape (n,)
    :param tracks: structured array of tracks, shape (n, P)
    :param first_row: row number (in the raw file) of the first jet of this chunk
    :return: dict of arrays for the jets we keep
        (tracks, mask, origin, vertex, jets, label, raw_index)
    """
    #decide which jets to keep
    valid = tracks[TRACK_VALID_FIELD].astype(bool)
    label_ids = jets[JET_LABEL_FIELD].astype(np.int64)
    known_label = np.isin(label_ids, list(LABEL_IDS)) # the flavor is one we know
    enough_tracks = valid.sum(1) >= MIN_TRACKS  # the jet has enough valid tracks
    keep = np.flatnonzero(known_label & enough_tracks)   # row numbers of the jets we keep

    # drop  other jets and move the valid tracks to the front
    jets = jets[keep]
    tracks, valid = tracks_to_front(tracks[keep], valid[keep])

    # turn raw label numbers (0, 4, 5, 15) into class numbers (0, 1, 2, 3)
    labels = np.zeros(len(jets), np.int64)
    for raw_id, class_index in LABEL_IDS.items():
        labels[jets[JET_LABEL_FIELD] == raw_id] = class_index

    #  put track columns side by side in one array of shape
    # (n, P, number of track columns). Slots without a valid track get 0.
    track_columns = []
    for field in TRACK_FIELDS:
        track_columns.append(tracks[field].astype(np.float32))
    track_array = np.stack(track_columns, axis=2)
    track_array[~valid] = 0.0

    #same for the jet columns, shape (n, 3)
    jet_columns = []
    for field in JET_FIELDS:
        jet_columns.append(jets[field].astype(np.float32))
    jet_array = np.stack(jet_columns, axis=1)

    # origin and vertex of each track. Slots without a valid track get -1.
    origin = tracks[TRACK_ORIGIN_FIELD].astype(np.int8)
    origin[~valid] = -1
    vertex = tracks[TRACK_VERTEX_FIELD].astype(np.int16)
    vertex[~valid] = -1

    #  remember which row of the raw file each kept jet came from
    # keep counts from the start of this chunk, so we add first_row
    raw_index = keep.astype(np.int64) + first_row

    out = {"tracks": track_array, "mask": valid, "origin": origin, "vertex": vertex, "jets": jet_array, "label": labels, "raw_index": raw_index}

    return out


def append_arrays(out, arrays):
    """
    Add one chunk's arrays to the end of the datasets in a split file.

    The first time a name is seen, its dataset is created. After that, the
    dataset is made longer and the new rows are written at the end.

    :param out: h5py file that is open for writing
    :param arrays: dict from convert_chunk
    """
    for name, array in arrays.items():
        if name not in out:
            # First chunk: create the dataset. maxshape with None in the
            # first place means "this dataset can grow to any number of rows".
            out.create_dataset(name, data=array, maxshape=(None,) + array.shape[1:], chunks=True)
            continue

        # Later chunks: make room for the new rows, then write them.
        dataset = out[name]
        old = dataset.shape[0]
        dataset.resize(old + len(array), axis=0)
        dataset[old:] = array


def prepare_split(raw_path, out_path, split, max_jets=None):
    """
    Write one split file from one raw file, a chunk at a time.

    :param raw_path: raw split file from the record
    :param out_path: <root>/splits/<split>/jetset.h5
    :param split: train, val or test
    :param max_jets: only read this many jets from the start of the raw file (for a quick check)
    :return: number of jets written
    """
    with h5py.File(raw_path, "r") as raw:
        #make sure the raw file has the tables and columns we need.
        if JET_GROUP not in raw or TRACK_GROUP not in raw:
            raise KeyError(f"{raw_path} has groups {list(raw)}; expected {JET_GROUP} and {TRACK_GROUP}")
        check_fields(raw[JET_GROUP], JET_FIELDS + [JET_LABEL_FIELD], "jets")
        check_fields(raw[TRACK_GROUP], TRACK_FIELDS + [TRACK_VALID_FIELD, TRACK_ORIGIN_FIELD, TRACK_VERTEX_FIELD], "tracks")

        # how many jets will we read, and how many track slots does a jet have?
        n_raw = raw[JET_GROUP].shape[0]
        if max_jets is not None:
            n_raw = min(n_raw, max_jets)
        n_slots = raw[TRACK_GROUP].shape[1]

        # write to a temporary file first. It gets its real name
        # only at the end, so a crash never leaves a half-written split file
        # under the real name.
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        temp_path = out_path + ".tmp"
        written = 0
        with h5py.File(temp_path, "w") as out:
            #  go through the raw file one chunk at a time
            for first_row in range(0, n_raw, CHUNK_JETS):
                last_row = min(first_row + CHUNK_JETS, n_raw)
                jets_chunk = raw[JET_GROUP][first_row:last_row]
                tracks_chunk = raw[TRACK_GROUP][first_row:last_row]
                arrays = convert_chunk(jets_chunk, tracks_chunk, first_row)
                append_arrays(out, arrays)
                written += len(arrays["label"])
                print(f"  {split}: {last_row}/{n_raw} jets read, {written} kept", flush=True)

            if written == 0:
                raise ValueError(f"{raw_path}: no jet has a known flavor and >= {MIN_TRACKS} valid tracks")

            #: store some extra info with the file
            out.attrs["dataset"] = "jetset"
            out.attrs["split"] = split
            out.attrs["raw_file"] = os.path.basename(raw_path)
            out.attrs["track_fields"] = TRACK_FIELDS
            out.attrs["max_particles"] = n_slots

    # everything worked, so give the file its real name
    os.replace(temp_path, out_path)
    print(f"wrote {out_path}: {written} of {n_raw} jets (known flavor and >= {MIN_TRACKS} tracks)", flush=True)
    return written


def prepare_splits(root, raw_files=None, overwrite=False, max_jets=None):
    """
    Write <root>/splits/{train,val,test}/jetset.h5 from the record's three raw files.

    :param root: folder that holds the raw files
    :param raw_files: dict that maps split -> raw file name inside root (default RAW_FILES)
    :param overwrite: if True, rewrite split files that already exist
    :param max_jets: only read this many jets from the start of each raw file (for a quick check)
    :return: list of the split files (both newly written and already there)
    """
    if raw_files is None:
        raw_files = RAW_FILES

    out_paths = []
    for split, raw_name in raw_files.items():
        out_path = os.path.join(root, "splits", split, "jetset.h5")
        out_paths.append(out_path)

        # Skip files that already exist, unless we were told to overwrite
        if os.path.exists(out_path) and not overwrite:
            continue

        raw_path = os.path.join(root, raw_name)
        if not os.path.exists(raw_path):
            raise FileNotFoundError(f"{raw_path} is missing; the record's three split files go in {root}")
        prepare_split(raw_path, out_path, split, max_jets=max_jets)
    return out_paths


def build_features(tracks, mask, jets):
    """
    Turn a block of JetSet jets into the arrays ParT needs.

    :param tracks: (N, P, len(TRACK_FIELDS)) raw track values, valid tracks first
    :param mask: (N, P) bool, True where the slot holds a valid track
    :param jets: (N, 3) pt, eta, phi
    :return: dict with
        features (N, 10, P)  the 10 numbers per track
        vectors  (N, 4, P)   px, py, pz, energy of each track
        points   (N, P, 2)   deta, dphi of each track
        mask     (N, P)      the same mask that was passed in
    """
    # Pull the track columns out by name, so we can write column["pt"]
    # and so on. We use float64 for the math to keep it accurate.
    column = {}
    for index, field in enumerate(TRACK_FIELDS):
        column[field] = tracks[:, :, index].astype(np.float64)
    deta = column["deta"]
    dphi = column["dphi"]
    pt = column["pt"]

    # We are about to take logs, and log(0) is minus infinity. Empty slots
    # hold zeros, so we put 1.0 there instead (log(1) = 0). The max(...)
    # with a tiny number protects valid tracks whose value is 0.
    safe_pt = np.where(mask, pt, 1.0)
    safe_ptfrac = np.where(mask, np.maximum(column["ptfrac"], 1e-12), 1.0)

    # Distance of each track from the jet center.
    delta_r = np.hypot(deta, dphi)

    # The 10 features. tanh squeezes a value into the range -1 to 1, which
    # keeps very large values from upsetting the model. The significance
    # is cut off at -20 and 20 and then divided by 10.
    log_pt = np.log(np.maximum(safe_pt, 1e-12))
    log_ptfrac = np.log(safe_ptfrac)
    tanh_d0 = np.tanh(column["d0"])
    tanh_z0 = np.tanh(column["z0SinTheta"])
    clipped_significance = np.clip(column["lifetimeSignedD0Significance"], -20.0, 20.0) / 10.0
    tanh_signed_d0 = np.tanh(column["lifetimeSignedD0"])
    tanh_signed_z0 = np.tanh(column["lifetimeSignedZ0SinTheta"])

    # Stack them into one array of shape (N, 10, P).
    features = np.stack([
        log_pt,
        log_ptfrac,
        delta_r,
        deta,
        dphi,
        tanh_d0,
        tanh_z0,
        clipped_significance,
        tanh_signed_d0,
        tanh_signed_z0,
    ], axis=1).astype(np.float32)

    # Multiplying by the mask sets everything in the empty slots to zero.
    features = features * mask[:, None, :]

    # The file stores deta relative to the jet. Add the jet's eta to get the
    # track's own eta. [:, None] changes the shape from (N,) to (N, 1) so
    # numpy can combine it with the (N, P) track arrays.
    jet_eta = jets[:, 1].astype(np.float64)[:, None]
    eta = jet_eta + deta

    # Momentum (px, py, pz) and energy of each track (treated as massless).
    px = pt * np.cos(dphi)
    py = pt * np.sin(dphi)
    pz = pt * np.sinh(eta)
    energy = pt * np.cosh(eta)

    vectors = np.stack([px, py, pz, energy], axis=1).astype(np.float32)
    vectors = vectors * mask[:, None, :]

    points = np.stack([deta, dphi], axis=2).astype(np.float32)
    points = points * mask[:, :, None]

    return {"features": features, "vectors": vectors, "points": points, "mask": mask}


def read_entries(path, entries):
    """
    Read some rows of a prepared JetSet split file and return them as ParT arrays.

    :param path: <root>/splits/<split>/jetset.h5
    :param entries: sorted array of row numbers to read
    :return: dict with features, vectors, points, mask, label (N,) int64 and origin (N, P) int64
    """
    entries = np.asarray(entries, dtype=np.int64)

    with h5py.File(path, "r") as handle:
        tracks = handle["tracks"][entries]
        mask = handle["mask"][entries].astype(bool)
        jets = handle["jets"][entries]
        label = handle["label"][entries].astype(np.int64)
        origin = handle["origin"][entries].astype(np.int64)

    arrays = build_features(tracks, mask, jets)
    arrays["label"] = label
    arrays["origin"] = origin
    return arrays


def count_entries(path):
    """
    Count the jets in a prepared split file.

    :param path: split file
    :return: number of jets (int)
    """
    with h5py.File(path, "r") as handle:
        return int(handle["mask"].shape[0])
