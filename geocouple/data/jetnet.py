import os
import hashlib
import shutil
import ssl
import urllib.request

import h5py
import numpy as np

# five jet classes -- the position in this list is the class label (g=0, q=1, ...)
CLASS_NAMES = ["g", "q", "t", "w", "z"]

# every jet has 30 particle
MAX_PARTICLES = 30

# names of 7 numbers we compute for every particle
FEATURE_NAMES = ["part_pt_log", "part_e_log", "part_logptrel", "part_logerel", "part_deltaR", "part_deta", "part_dphi"]

# the files live on Zenodo -- {name} gets replaced by the file name
ZENODO_RECORD = "6975118"
ZENODO_URL = "https://zenodo.org/api/records/" + ZENODO_RECORD + "/files/{name}/content"

# An MD5 sum is like a fingerprint of a file.
# We use these to check that a download is complete and not broken.
# MD5 sums from https://zenodo.org/api/records/6975118
# checked Oct 5, 2026
MD5 = {"g.hdf5": "4f537329da897a22a59762c9fd8b74da",
    "q.hdf5": "0ede789774bb74d4795c5d19d7ef66c6",
    "t.hdf5": "6c9d0663b352c85f74fcd2553e6872bf",
    "w.hdf5": "16cc265cb039f76bba43bab408916e3e",
    "z.hdf5": "90ffacd034dc87c802bc43385af9fea3",
}

# Each split is a (start, stop) slice of the shuffled jets, as fractions
# train = first 70%, val = next 15%, test = last 15%
SPLIT_FRACTIONS = {"train": (0.0, 0.7), "val": (0.7, 0.85), "test": (0.85, 1.0)}
SPLIT_SEED = 42

# How many bytes we read at a time: 1 << 20 is 2**20 bytes = 1 MB.
CHUNK_SIZE = 1 << 20


def file_md5(path):
    """
    Compute MD5 sum (the "fingerprint") of a file

    The file is read 1 MB at a time so a big file does not fill up memory.

    :param path: path of the file
    :return: the MD5 sum as a hex string
    """
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        while True:
            piece = handle.read(CHUNK_SIZE)
            if not piece:
                # An empty piece means we reached the end of the file.
                break
            digest.update(piece)
    return digest.hexdigest()


def ssl_context():
    """
    Make the SSL settings used for secure (https) downloads.

    Why this exists: the Python from python.org on macOS comes without the
    certificates needed to trust websites (until you run
    "Install Certificates.command"), so the default settings fail on
    zenodo.org. The certifi package has those certificates, and it is
    usually installed already because requests and pip use it.

    :return: ssl.SSLContext
    """
    try:
        import certifi
    except ImportError:
        # certifi is not installed, so use Python's default settings.
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def download_file(url, path, md5=None):
    """
    Download one file unless we already have a good copy

    The file is first saved under a temporary name ending in ".part". It only
    gets its real name after the download is finished (and the MD5 sum is
    correct, if one was given). This way a broken download can never be
    mistaken for a finished one.

    :param url: where to download from
    :param path: where to save the file
    :param md5: the MD5 sum we expect, or None to skip the check
    :return: path
    """
    # if a good copy is already there we are done
    if os.path.isfile(path):
        if md5 is None or file_md5(path) == md5:
            return path

    # make sure folder exists
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)

    # download into the temporary ".part" file
    partial_path = path + ".part"
    print(f"downloading {url} -> {path}", flush=True)
    with urllib.request.urlopen(url, context=ssl_context()) as response:
        with open(partial_path, "wb") as handle:
            shutil.copyfileobj(response, handle, CHUNK_SIZE)

    #check  fingerprint -- if it is wrong delete file and stop
    if md5 is not None:
        found = file_md5(partial_path)
        if found != md5:
            os.remove(partial_path)
            raise IOError(f"MD5 mismatch for {path}: got {found}, expected {md5}")

    # everything is fine so give file its real name
    os.replace(partial_path, path)
    return path


def download(root, classes=None):
    """
    Make sure every class file is in ``root``. Missing ones are downloaded.

    :param root: folder that holds the .hdf5 files
    :param classes: class names to get (default: all five)
    :return: dict that maps class name -> path of its file
    """
    if classes is None:
        classes = CLASS_NAMES

    paths = {}
    for class_name in classes:
        file_name = class_name + ".hdf5"
        url = ZENODO_URL.format(name=file_name)
        save_path = os.path.join(root, file_name)
        paths[class_name] = download_file(url, save_path, MD5[file_name])
    return paths


def split_indices(n_jets, split, seed=SPLIT_SEED):
    """
    Get jet numbers that belong to one split of one class file

    How it works: shuffle the numbers 0 .. n_jets-1, take one slice of the
    shuffled list (for example the first 70% for train), then sort that slice

    :param n_jets: number of jets in the class file
    :param split: "train", "val" or "test"
    :param seed: seed of the shuffle (keep the default so the splits never change)
    :return: sorted int array of jet numbers
    """
    if split not in SPLIT_FRACTIONS:
        raise KeyError(f"unknown split {split}; have: {', '.join(SPLIT_FRACTIONS)}")
    start_fraction, stop_fraction = SPLIT_FRACTIONS[split]

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_jets)

    # Turn the fractions into positions in the shuffled list
    start = int(round(start_fraction * n_jets))
    stop = int(round(stop_fraction * n_jets))

    chosen = order[start:stop]
    return np.sort(chosen)


def real_particles_first(particles):
    """
    In every jet, move the real particles to the front and the empty slots
    to the back. The real particles stay in the same order as before.

    :param particles: (N, 30, 4) array; the last column is the mask
    :return: array of the same shape
    """
    is_real = particles[:, :, 3] > 0.5
    is_empty = ~is_real

    # argsort gives the order that would sort each row. When sorting
    # True/False values, False comes first. Real particles have
    # is_empty = False, so they end up at the front. kind="stable" means
    # items that are equal keep their original order
    order = np.argsort(is_empty, axis=1, kind="stable")

    # reorder particles of each jet using that order
    return np.take_along_axis(particles, order[:, :, None], axis=1)


def prepare_splits(root, classes=None, download_missing=True, overwrite=False):
    """
    Write the file <root>/splits/<split>/<class>.h5 for every class and split.

    :param root: folder that holds (or will hold) the raw .hdf5 files
    :param classes: class names (default: all five)
    :param download_missing: if True, download raw files that are missing
    :param overwrite: if True, rewrite split files that already exist
    :return: list of the split files (both newly written and already there)
    """
    if classes is None:
        classes = CLASS_NAMES
    if download_missing:
        download(root, classes)

    written = []
    for class_name in classes:
        # load raw file of this class into memory
        raw_path = os.path.join(root, class_name + ".hdf5")
        if not os.path.isfile(raw_path):
            raise FileNotFoundError(f"{raw_path} is missing; call download({root!r})")
        with h5py.File(raw_path, "r") as raw:
            particles = raw["particle_features"][:]
            jets = raw["jet_features"][:]

        # put real particles at front of every jet
        particles = real_particles_first(particles.astype(np.float32))

        # write one file for each split (train, val, test).
        for split in SPLIT_FRACTIONS:
            out_path = os.path.join(root, "splits", split, class_name + ".h5")
            written.append(out_path)

            # skip files that already exist unless we were told to overwrite
            if os.path.exists(out_path) and not overwrite:
                continue

            # which jets go into this split
            index = split_indices(len(particles), split)

            # write to a temporary file first, then rename it
            # this way a crash in the middle never leaves a half-written split file
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            temp_path = out_path + ".tmp"
            with h5py.File(temp_path, "w") as out:
                out.create_dataset("particles", data=particles[index])
                out.create_dataset("jets", data=jets[index].astype(np.float32))
                out.create_dataset("raw_index", data=index)
                # Extra info stored with the file
                out.attrs["dataset"] = "jetnet"
                out.attrs["class_name"] = class_name
                out.attrs["label"] = CLASS_NAMES.index(class_name)
                out.attrs["split"] = split
                out.attrs["max_particles"] = MAX_PARTICLES
            os.replace(temp_path, out_path)
            print(f"wrote {out_path}: {len(index)} jets", flush=True)
    return written


def build_features(particles, jets):
    """
    Turn a block of JetNet jets into the arrays ParT needs

    :param particles: (N, 30, 4) etarel, phirel, ptrel, mask (real particles first)
    :param jets: (N, 4) pt, eta, mass, num_particles
    :return: dict with
        features (N, 7, 30)  the 7 numbers per particle
        vectors  (N, 4, 30)  px, py, pz, energy of each particle
        points   (N, 30, 2)  etarel, phirel of each particle
        mask     (N, 30)     True where the slot holds a real particle
    """
    # pull out columns -- we use float64 for math to keep it accurate
    etarel = particles[:, :, 0].astype(np.float64)
    phirel = particles[:, :, 1].astype(np.float64)
    ptrel = particles[:, :, 2].astype(np.float64)
    mask = particles[:, :, 3] > 0.5

    # Jet values. [:, None] changes the shape from (N,) to (N, 1) so numpy
    # can combine them with the (N, 30) particle arrays.
    jet_pt = jets[:, 0].astype(np.float64)[:, None]
    jet_eta = jets[:, 1].astype(np.float64)[:, None]

    # file stores values relative to the jet --convert them back
    pt = ptrel * jet_pt
    eta = jet_eta + etarel

    # Momentum (px, py, pz) and energy of each particle (treated as massless)
    px = pt * np.cos(phirel)
    py = pt * np.sin(phirel)
    pz = pt * np.sinh(eta)
    energy = pt * np.cosh(eta)

    # Jet energy = sum of the energies of its real particles
    jet_energy = (energy * mask).sum(1, keepdims=True)

    # we take logs, and log(0) is minus infinity. Empty slots
    # hold zeros, so we put 1.0 there instead (log(1) = 0). The max(...)
    # below also protects against dividing by zero.
    safe_pt = np.where(mask, pt, 1.0)
    safe_energy = np.where(mask, energy, 1.0)
    safe_ptrel = np.where(mask, ptrel, 1.0)
    energy_fraction = energy / np.maximum(jet_energy, 1e-12)
    safe_erel = np.where(mask, energy_fraction, 1.0)

    # distance of each particle from the jet center.
    delta_r = np.hypot(etarel, phirel)

    # 7 features  -- each one is shifted and scaled: (value - shift) * scale
    log_pt = (np.log(safe_pt) - 1.7) * 0.7
    log_energy = (np.log(safe_energy) - 2.0) * 0.7
    log_ptrel = (np.log(safe_ptrel) + 4.7) * 0.7
    log_erel = (np.log(safe_erel) + 4.7) * 0.7
    scaled_delta_r = (delta_r - 0.2) * 4.0

    # stack them into one array of shape (N, 7, 30), in the FEATURE_NAMES order
    features = np.stack([log_pt,log_energy,log_ptrel,log_erel,scaled_delta_r,etarel,phirel], axis=1).astype(np.float32)

    # multiplying by mask sets everything in the empty slots to zero
    features = features * mask[:, None, :]

    vectors = np.stack([px, py, pz, energy], axis=1).astype(np.float32)
    vectors = vectors * mask[:, None, :]

    points = np.stack([etarel, phirel], axis=2).astype(np.float32)
    points = points * mask[:, :, None]

    return {"features": features, "vectors": vectors, "points": points, "mask": mask}


def read_entries(path, entries):
    """
    Read some rows of one prepared split file and return them as ParT arrays.

    :param path: a <root>/splits/<split>/<class>.h5 file
    :param entries: sorted array of row numbers to read
    :return: dict with features, vectors, points, mask and label (N,) int64
    """
    entries = np.asarray(entries, dtype=np.int64)

    with h5py.File(path, "r") as handle:
        particles = handle["particles"][entries]
        jets = handle["jets"][entries]
        label = int(handle.attrs["label"])

    arrays = build_features(particles, jets)

    # every jet in this file has the same class, so the label array is just
    # that one number repeated once per jet
    arrays["label"] = np.full(len(entries), label, dtype=np.int64)
    return arrays


def count_entries(path):
    """
    Count jets in a prepared split file

    :param path: split file
    :return: number of jets (int)
    """
    with h5py.File(path, "r") as handle:
        return int(handle["particles"].shape[0])
