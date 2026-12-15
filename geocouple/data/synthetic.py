import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..geometry.numpy_ref import adjacency_points_numpy, node_frc_numpy
from ..geometry.orc import node_orc_from_edges, orc_for_edges

# settings for one cloud
MAX_PARTICLES = 60
MIN_POINTS = 30
MAX_POINTS = 60
RADIUS = 1.0  # points closer than this get an edge (see the top of the file for why 1.0)
BLOB_SIGMA = 0.55  # how spread out each blob is
BLOB_SIZES = (10, 17)  # each blob gets between 10 and 16 points
MIN_BLOBS = 2
MAX_BLOBS = 4
CENTER_BOX = 3.5  # blob centers are picked inside [-3.5, 3.5] by [-3.5, 3.5]
MIN_CENTER_DISTANCE = 3.0  # blob centers must be at least this far apart so blobs do not touch
CHAIN_STEP = 0.8  # distance between chain points, less than RADIUS but 2 steps is more than RADIUS
CHAIN_JITTER = 0.05  # small random sideways shift of chain points
CHAIN_START = 1.3  # the first chain point is this far from the blob center
CHAIN_PROBABILITY = 0.7  # chance that two blobs next to each other (in random order) get a chain

# settings for labels
VERSIONS = ("curvature", "beyond_clustering", "degree", "null")  # versions with a marked point
SHAPE_VERSIONS = ("shapes",)  # version where the label is the shape of the cloud
ALL_VERSIONS = VERSIONS + SHAPE_VERSIONS
SHAPES = ("disk", "ring", "line")  # labels 0, 1, 2
DISK_MEAN_DEGREE = 6.0  # disk radius is sqrt(n / 6), which gives about this average degree away from the edge
SHAPE_STEP_JITTER = 0.03  # small random shift of ring and line points along the shape
SHAPES_GIVE_COORDINATES = False  # if False, x and y features are zero and only the graph tells the shape
LOW_DEGREE = (2, 4)  # degree range for class 0 in the degree version (both ends included)
HIGH_DEGREE = (6, 12)  # degree range for class 1 in the degree version (both ends included)
ORC_BIN_WIDTH = 0.1  # bin size for node orc when matching classes in the degree version
CLUSTERING_BIN_WIDTH = 0.2  # bin size for the clustering coefficient in the degree version
NEIGHBOR_DEGREE_BIN_WIDTH = 0.5  # bin size for the neighbors' mean degree in the beyond_clustering version

# settings for splits
SPLIT_SIZES = {"train": 20000, "val": 2000, "test": 4000}
SPLIT_SEEDS = {"train": 101, "val": 202, "test": 303}  # different seeds so each split has different clouds
ALPHA = 0.5  # alpha used for orc, same as in the rest of the paper
NUM_FEATURES = 4


def dataset_name(version):
    """
    Name of a version as used in datasets.py, the configs and the split names

    :param version: one of ALL_VERSIONS
    :return: for example synth_curvature
    """
    if version not in ALL_VERSIONS:
        raise KeyError(f"unknown synthetic version {version!r}, have: {', '.join(ALL_VERSIONS)}")
    return "synth_" + version


def make_cloud(rng):
    """
    Make one cloud of blobs and chains, and try again until it has 30 to 60 points

    :param rng: numpy random generator
    :return: tuple (points (n, 2) float64, role (n,) int8 where 0 = blob point and 1 = chain point)
    """
    while True:
        num_blobs = int(rng.integers(MIN_BLOBS, MAX_BLOBS + 1))

        # pick blob centers until they are all far enough apart
        while True:
            centers = rng.uniform(-CENTER_BOX, CENTER_BOX, size=(num_blobs, 2))
            distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
            np.fill_diagonal(distances, np.inf)
            if distances.min() > MIN_CENTER_DISTANCE:
                break

        point_groups = []
        role_groups = []

        # make the blobs
        for center in centers:
            blob_size = int(rng.integers(BLOB_SIZES[0], BLOB_SIZES[1]))
            blob_points = center + rng.normal(0.0, BLOB_SIGMA, size=(blob_size, 2))
            point_groups.append(blob_points)
            role_groups.append(np.zeros(blob_size, np.int8))

        # go through the blobs in a random order and maybe connect each pair with a chain
        # we always make at least one chain since most versions need chain points
        blob_order = rng.permutation(num_blobs)
        num_chains = 0
        for i in range(num_blobs - 1):
            start_center = centers[blob_order[i]]
            end_center = centers[blob_order[i + 1]]
            is_last_pair = i == num_blobs - 2
            if rng.random() < CHAIN_PROBABILITY or (is_last_pair and num_chains == 0):
                num_chains += 1
                direction = end_center - start_center
                length = np.linalg.norm(direction)
                direction = direction / length
                sideways = np.array([-direction[1], direction[0]])
                distances_along = np.arange(CHAIN_START, length - CHAIN_START + 1e-9, CHAIN_STEP)
                for distance in distances_along:
                    chain_point = start_center + distance * direction + sideways * rng.normal(0.0, CHAIN_JITTER)
                    point_groups.append(chain_point[None, :])
                    role_groups.append(np.ones(1, np.int8))

        points = np.concatenate(point_groups)
        role = np.concatenate(role_groups)
        if MIN_POINTS <= len(points) <= MAX_POINTS:
            # center the cloud so its position does not give anything away
            points = points - points.mean(0, keepdims=True)
            return points, role


def shape_graph_is_as_intended(shape, points):
    """
    Check that a ring or line has graph it should have

    :param shape: one of SHAPES
    :param points: (n, 2) positions, in the order they were placed along the shape
    :return: always True for a disk. for a ring, True if every point has degree 2.
        for a line, True if the two end points have degree 1 and the rest have degree 2
    """
    if shape == "disk":
        return True
    points_3d = np.concatenate([points, np.zeros((len(points), 1))], axis=1)
    degree = adjacency_points_numpy(points_3d, RADIUS).sum(1)
    if shape == "ring":
        return bool(np.all(degree == 2))
    return bool(degree[0] == 1 and degree[-1] == 1 and np.all(degree[1:-1] == 2))


def make_shape_cloud(rng, shape):
    """
    Make one cloud from one shape with 30 to 60 points centered at the origin

    the number of points is picked first and the same way for every shape
    so it does not tell you the label.

    :param rng: numpy random generator
    :param shape: one of SHAPES
    :return: (points (n, 2) float64 in random order, role (n,) int8, all 0)
    """
    n = int(rng.integers(MIN_POINTS, MAX_POINTS + 1))
    while True:
        if shape == "disk":
            # points spread evenly in a disk (the square root keeps the density even)
            disk_radius = np.sqrt(n / DISK_MEAN_DEGREE)
            distance = disk_radius * np.sqrt(rng.random(n))
            angle = rng.uniform(0.0, 2.0 * np.pi, n)
            points = np.stack([distance * np.cos(angle), distance * np.sin(angle)], axis=1)
        elif shape == "ring":
            # n points around a circle -- each about CHAIN_STEP apart
            ring_radius = n * CHAIN_STEP / (2.0 * np.pi)
            angle = 2.0 * np.pi * np.arange(n) / n + rng.normal(0.0, SHAPE_STEP_JITTER, n) / ring_radius
            distance = ring_radius + rng.normal(0.0, CHAIN_JITTER, n)
            points = np.stack([distance * np.cos(angle), distance * np.sin(angle)], axis=1)
        elif shape == "line":
            # n points on a straight line -- each about CHAIN_STEP apart rotated by a random angle
            along = CHAIN_STEP * np.arange(n) + rng.normal(0.0, SHAPE_STEP_JITTER, n)
            across = rng.normal(0.0, CHAIN_JITTER, n)
            rotation = rng.uniform(0.0, 2.0 * np.pi)
            x = along * np.cos(rotation) - across * np.sin(rotation)
            y = along * np.sin(rotation) + across * np.cos(rotation)
            points = np.stack([x, y], axis=1)
        else:
            raise KeyError(f"unknown shape {shape!r}-- have: {', '.join(SHAPES)}")
        if shape_graph_is_as_intended(shape, points):
            break

    # shuffle points so their order does not show how they were placed
    points = points[rng.permutation(n)]
    points = points - points.mean(0, keepdims=True)
    return points, np.zeros(n, np.int8)


def make_shape_sample(rng):
    """
    Make one labeled shape cloud. the label is picked at random first then the cloud is made from that shape

    :param rng: numpy random generator
    :return: dict with the same keys as make_sample. mark is -1 and marked_* values are averages over all points in the cloud
    """
    label = int(rng.integers(len(SHAPES)))
    points, role = make_shape_cloud(rng, SHAPES[label])
    noise = rng.normal(0.0, 1.0, size=len(points))
    quantities = graph_quantities(points, with_orc=True)
    out = {"points": points,
           "role": role,
           "noise": noise,
           "mark": -1,
           "label": label,
           "degree_histogram": np.bincount(quantities["degree"], minlength=MAX_PARTICLES)[:MAX_PARTICLES],
           "marked_degree": float(quantities["degree"].mean()),
           "marked_clustering": float(quantities["clustering"].mean()),
           "marked_orc": float(quantities["orc"].mean()),
           "marked_frc": float(quantities["frc"].mean()),
           "marked_neighbor_degree": float(quantities["neighbor_degree"].mean())
           }

    return out


def clustering_coefficient(adjacency):
    """
    Clustering coefficient of every node: C_i = 2 T_i / (d_i (d_i - 1))

    T_i is the number of triangles that include node i and d_i is its degree.
    nodes with degree 0 or 1 get 0, same as networkx.clustering.

    :param adjacency: boolean adjacency matrix (n, n)
    :return: float64 array (n,)
    """
    adjacency_float = adjacency.astype(np.float64)
    degree = adjacency_float.sum(1)
    # the diagonal of A^3 counts each triangle through a node twice, so divide by 2
    triangles = np.diag(adjacency_float @ adjacency_float @ adjacency_float) / 2.0
    neighbor_pairs = degree * (degree - 1.0) / 2.0
    return np.where(neighbor_pairs > 0, triangles / np.maximum(neighbor_pairs, 1.0), 0.0)


def pairs_closed_by_a_longer_path(adjacency):
    """
    For every node, count the pairs of its neighbors that have another neighbor in common

    if node i has neighbors u and v, and u and v are both connected to some
    other node w, then i - u - w - v - i is a loop of length 4. the
    clustering coefficient only counts loops of length 3 (triangles), so it
    misses these. orc does notice them.

    :param adjacency: boolean adjacency matrix (n, n)
    :return: int64 array (n,)
    """
    adjacency_int = adjacency.astype(np.int64)
    # common_neighbors[u, v] = how many neighbors u and v share
    common_neighbors = adjacency_int @ adjacency_int
    counts = np.zeros(len(adjacency), np.int64)
    for node in range(len(adjacency)):
        neighbors = np.nonzero(adjacency[node])[0]
        for a in range(len(neighbors)):
            for b in range(a + 1, len(neighbors)):
                # the node itself is always one shared neighbor, so we need more than 1
                if common_neighbors[neighbors[a], neighbors[b]] - 1 > 0:
                    counts[node] += 1
    return counts


def graph_quantities(points, with_orc=True):
    """
    Build the graph of a cloud and compute the values the labels use for every point

    :param points: (n, 2) positions
    :param with_orc: if True, also compute node orc (this is the slow part)
    :return: dict with adjacency (n, n), and degree, triangles, clustering,
        four_cycles, neighbor_degree, frc and (if with_orc) orc, each (n,)
    """
    n = len(points)
    # add a column of zeros: the repo's graph code treats three columns as normal positions,
    # but two columns as (eta, phi) with phi wrapping around
    points_3d = np.concatenate([points, np.zeros((n, 1))], axis=1)
    adjacency = adjacency_points_numpy(points_3d, RADIUS)
    adjacency_float = adjacency.astype(np.float64)
    degree = adjacency.sum(1)

    triangles = np.rint(np.diag(adjacency_float @ adjacency_float @ adjacency_float) / 2.0).astype(np.int64)
    # mean degree of each point's neighbors (points with no neighbors get 0)
    neighbor_degree = (adjacency_float @ degree) / np.maximum(degree, 1)

    quantities = {"adjacency": adjacency,
                  "degree": degree.astype(np.int64),
                  "triangles": triangles,
                  "clustering": clustering_coefficient(adjacency),
                  "four_cycles": pairs_closed_by_a_longer_path(adjacency),
                  "neighbor_degree": neighbor_degree,
                  "frc": node_frc_numpy(adjacency).astype(np.float64)}

    if with_orc:
        # each edge once: only look above the diagonal
        src, dst = np.nonzero(np.triu(adjacency, k=1))
        edge_orc = orc_for_edges(n, src, dst, alpha=ALPHA)
        quantities["orc"] = node_orc_from_edges(n, src, dst, edge_orc).astype(np.float64)
    return quantities


def candidates(version, role, quantities, noise):
    """
    find which points can be marked for each class for one version

    :param version: one of VERSIONS
    :param role: (n,) 0 = blob point, 1 = chain point
    :param quantities: dict from graph_quantities
    :param noise: (n,) noise feature
    :return: dict class -> array of point indices. the beyond_clustering and degree
        versions also have the key "bins", the bin number of every point
    """
    degree = quantities["degree"]
    triangles = quantities["triangles"]

    if version == "curvature":
        chain_points = np.nonzero((role == 1) & (degree == 2) & (triangles == 0))[0]
        blob_points = np.nonzero((role == 0) & (degree == 2) & (triangles == 1))[0]
        return {0: blob_points, 1: chain_points}

    if version == "beyond_clustering":
        chain_points = np.nonzero((role == 1) & (degree == 2) & (triangles == 0))[0]
        # blob points with degree 2 and no triangle (like a chain point),
        # but whose two neighbors share another neighbor (a loop of length 4)
        blob_points = np.nonzero((role == 0) & (degree == 2) & (triangles == 0)
                                 & (quantities["four_cycles"] >= 1))[0]
        bins = np.floor(quantities["neighbor_degree"] / NEIGHBOR_DEGREE_BIN_WIDTH).astype(np.int64)
        return {0: blob_points, 1: chain_points, "bins": bins}

    if version == "degree":
        low_points = np.nonzero((degree >= LOW_DEGREE[0]) & (degree <= LOW_DEGREE[1]))[0]
        high_points = np.nonzero((degree >= HIGH_DEGREE[0]) & (degree <= HIGH_DEGREE[1]))[0]
        # one bin for each (orc bin, clustering bin) pair, so both are matched at once
        orc_bins = np.floor(quantities["orc"] / ORC_BIN_WIDTH).astype(np.int64)
        clustering_bins = np.floor(quantities["clustering"] / CLUSTERING_BIN_WIDTH).astype(np.int64)
        bins = orc_bins * 1000 + clustering_bins
        return {0: low_points, 1: high_points, "bins": bins}

    if version == "null":
        all_points = np.arange(len(role))
        return {0: all_points, 1: all_points}

    raise KeyError(version)


def choose_mark(version, rng, role, quantities, noise):
    """
    pick the class and the marked point, or return None if the cloud cannot be used

    a cloud is only used if both classes have at least one point to pick from.
    then the class is a coin flip, and the marked point is picked at random
    from that class's points.

    :param version: one of VERSIONS
    :param rng: numpy random generator
    :param role: (n,) roles
    :param quantities: dict from graph_quantities
    :param noise: (n,) noise feature
    :return: (mark, label), or None if a new cloud is needed
    """
    pools = candidates(version, role, quantities, noise)

    if version == "null":
        mark = int(rng.integers(len(role)))
        label = int(noise[mark] > 0)
        return mark, label

    if "bins" in pools:
        # only use bins that have points from both classes.
        # we pick the bin before the class, so the bin looks the same for both classes
        bins = pools["bins"]
        class0_bins = np.unique(bins[pools[0]])
        class1_bins = np.unique(bins[pools[1]])
        shared_bins = np.intersect1d(class0_bins, class1_bins)
        if len(shared_bins) == 0:
            return None
        chosen_bin = shared_bins[int(rng.integers(len(shared_bins)))]
        label = int(rng.integers(2))
        pool = pools[label][bins[pools[label]] == chosen_bin]
        mark = int(pool[int(rng.integers(len(pool)))])
        return mark, label

    if len(pools[0]) == 0 or len(pools[1]) == 0:
        return None
    label = int(rng.integers(2))
    pool = pools[label]
    mark = int(pool[int(rng.integers(len(pool)))])
    return mark, label


def make_sample(version, seed, index):
    """
    make one labeled cloud. the same (version, seed, index) always gives the same cloud

    :param version: one of ALL_VERSIONS
    :param seed: seed of the split
    :param index: position of the sample in the split
    :return: dict with points, role, noise, mark, label, degree_histogram and the
        marked point's degree, clustering, orc, frc and neighbor degree
    """
    # each sample gets its own random generator, so samples can be made in any
    # order or in parallel and still come out the same.
    # VERSIONS comes first in ALL_VERSIONS, so the old versions keep the same numbers and clouds
    rng = np.random.default_rng([seed, ALL_VERSIONS.index(version), index])
    if version in SHAPE_VERSIONS:
        return make_shape_sample(rng)

    # only the degree version needs orc to pick the mark. for the others we
    # compute orc once at the end instead of for every rejected cloud
    needs_orc_to_choose = version == "degree"
    while True:
        points, role = make_cloud(rng)
        noise = rng.normal(0.0, 1.0, size=len(points))
        quantities = graph_quantities(points, with_orc=needs_orc_to_choose)
        choice = choose_mark(version, rng, role, quantities, noise)
        if choice is not None:
            break
    if not needs_orc_to_choose:
        quantities = graph_quantities(points, with_orc=True)

    mark, label = choice
    return {"points": points, "role": role, "noise": noise, "mark": mark, "label": label,
            "degree_histogram": np.bincount(quantities["degree"], minlength=MAX_PARTICLES)[:MAX_PARTICLES],
            "marked_degree": int(quantities["degree"][mark]),
            "marked_clustering": float(quantities["clustering"][mark]),
            "marked_orc": float(quantities["orc"][mark]),
            "marked_frc": float(quantities["frc"][mark]),
            "marked_neighbor_degree": float(quantities["neighbor_degree"][mark])}


def make_sample_job(job):
    """
    calls make_sample with one tuple, because ProcessPoolExecutor.map passes one argument

    :param job: tuple (version, seed, index)
    :return: dict from make_sample
    """
    version, seed, index = job
    return make_sample(version, seed, index)


def generate(version, n_samples, seed, workers=1):
    """
    Make n_samples labeled clouds and pad them into arrays of the same size

    :param version: one of ALL_VERSIONS
    :param n_samples: number of clouds
    :param seed: seed of the split
    :param workers: number of processes, 1 means run here without extra processes
    :return: dict of arrays (see the top of the file), plus degree_histogram (N, P)
    """
    jobs = []
    for index in range(n_samples):
        jobs.append((version, seed, index))

    if workers > 1:
        # use "spawn" like data/cache.py does, because GraphRicciCurvature breaks if forked
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context) as executor:
            samples = list(executor.map(make_sample_job, jobs, chunksize=16))
    else:
        samples = []
        for job in jobs:
            samples.append(make_sample_job(job))

    arrays = {"points": np.zeros((n_samples, MAX_PARTICLES, 2), np.float32),
              "noise": np.zeros((n_samples, MAX_PARTICLES), np.float32),
              "mask": np.zeros((n_samples, MAX_PARTICLES), bool),
              "role": np.full((n_samples, MAX_PARTICLES), -1, np.int8),
              "mark": np.zeros(n_samples, np.int16),
              "label": np.zeros(n_samples, np.int64),
              "degree_histogram": np.zeros((n_samples, MAX_PARTICLES), np.int16),
              "marked_degree": np.zeros(n_samples, np.float32),
              # whole number for marked point versions, average for shapes
              "marked_clustering": np.zeros(n_samples, np.float32),
              "marked_orc": np.zeros(n_samples, np.float32),
              "marked_frc": np.zeros(n_samples, np.float32),
              "marked_neighbor_degree": np.zeros(n_samples, np.float32)}

    per_cloud_keys = ("mark", "label", "degree_histogram", "marked_degree", "marked_clustering",
                      "marked_orc", "marked_frc", "marked_neighbor_degree")
    for row, sample in enumerate(samples):
        n = len(sample["points"])
        arrays["points"][row, :n] = sample["points"]
        arrays["noise"][row, :n] = sample["noise"]
        arrays["mask"][row, :n] = True
        arrays["role"][row, :n] = sample["role"]
        for key in per_cloud_keys:
            arrays[key][row] = sample[key]
    return arrays


def write_split(path, version, split, arrays):
    """
    Save one split to a file -- it is written to a temporary file first then renamed

    :param path: output .h5 path
    :param version: one of ALL_VERSIONS
    :param split: train, val or test
    :param arrays: dict from generate
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp_path = path + ".tmp"
    with h5py.File(temp_path, "w") as out_file:
        for key, values in arrays.items():
            out_file.create_dataset(key, data=values)
        out_file.attrs["dataset"] = dataset_name(version)
        out_file.attrs["split"] = split
        out_file.attrs["max_particles"] = MAX_PARTICLES
        out_file.attrs["radius"] = RADIUS
    os.replace(temp_path, path)


def split_path(root, version, split):
    """
    File path of one split of one version

    :param root: the synthetic data folder (paths.SYNTHETIC_ROOT)
    :param version: one of ALL_VERSIONS
    :param split: train, val or test
    :return: path
    """
    return os.path.join(root, version, "splits", split, "synthetic.h5")


def prepare_splits(root, versions=ALL_VERSIONS, sizes=None, workers=1, overwrite=False):
    """
    Write the train, val and test files for every version

    :param root: the synthetic data folder
    :param versions: which versions to write
    :param sizes: dict split -> number of clouds (SPLIT_SIZES if None)
    :param workers: number of processes for making clouds
    :param overwrite: if False, files that already exist are skipped
    :return: list of the split file paths
    """
    if sizes is None:
        sizes = SPLIT_SIZES
    written = []
    for version in versions:
        for split, size in sizes.items():
            path = split_path(root, version, split)
            written.append(path)
            if os.path.exists(path) and not overwrite:
                continue
            arrays = generate(version, int(size), SPLIT_SEEDS[split], workers=workers)
            write_split(path, version, split, arrays)
            class_shares = np.bincount(arrays["label"]) / len(arrays["label"])
            print(f"wrote {path}: {size} clouds, class shares {np.round(class_shares, 3).tolist()}", flush=True)
    return written


def build_features(points, noise, mask, mark, give_coordinates=True):
    """
    Turn saved clouds into the arrays the model takes as input

    :param points: (N, P, 2) positions
    :param noise: (N, P) noise feature
    :param mask: (N, P) True for real points, False for padding
    :param mark: (N,) marked point of each cloud, -1 means no marked point (shapes version)
    :param give_coordinates: if False, the x and y features are zero (the graph
        coordinates in "points" stay, since the graph is built from them)
    :return: dict with features (N, 4, P), vectors (N, 4, P) all zeros,
        points (N, P, 3) with z = 0, and mask (N, P)
    """
    n_clouds = len(points)

    # is_marked is 1 at the marked point and 0 everywhere else
    is_marked = np.zeros(mask.shape, np.float32)
    mark = mark.astype(np.int64)
    has_mark = mark >= 0
    is_marked[np.arange(n_clouds)[has_mark], mark[has_mark]] = 1.0

    coordinates = points.transpose(0, 2, 1)  # (N, 2, P)
    if not give_coordinates:
        coordinates = np.zeros_like(coordinates)

    features = np.concatenate([coordinates, is_marked[:, None, :], noise[:, None, :]], axis=1).astype(np.float32)
    features = features * mask[:, None, :]  # set padding to zero

    zeros_column = np.zeros(points.shape[:2] + (1,), points.dtype)
    points_3d = np.concatenate([points, zeros_column], axis=2).astype(np.float32)
    vectors = np.zeros((n_clouds, 4, points.shape[1]), np.float32)
    return {"features": features, "vectors": vectors, "points": points_3d, "mask": mask}


def read_entries(path, entries):
    """
    Load some clouds from a split file as model inputs

    :param path: a split file
    :param entries: sorted row numbers
    :return: dict from build_features plus label (N,)
    """
    entries = np.asarray(entries, dtype=np.int64)
    with h5py.File(path, "r") as in_file:
        points = in_file["points"][entries]
        noise = in_file["noise"][entries]
        mask = in_file["mask"][entries].astype(bool)
        mark = in_file["mark"][entries]
        label = in_file["label"][entries]
        is_shapes = str(in_file.attrs.get("dataset", "")) == dataset_name("shapes")

    # only the shapes version can hide the coordinates
    give_coordinates = SHAPES_GIVE_COORDINATES or not is_shapes
    arrays = build_features(points, noise, mask, mark, give_coordinates=give_coordinates)
    arrays["label"] = label.astype(np.int64)
    return arrays


def count_entries(path):
    """
    number of clouds in a split file

    :param path: a split file
    :return: int
    """
    with h5py.File(path, "r") as in_file:
        return int(in_file["label"].shape[0])


def check_generator(arrays, folds=5, seed=0):
    """
    Check whether simple values of the marked point can predict the label

    Trains a logistic regression on each input below and reports its 5-fold cross validated accuracy:
    (a) the marked point's degree
    (b1) its node orc
    (b2) its node orc and node frc
    (c) its noise feature
    (d) the cloud's degree histogram and number of points
    (e) its clustering coefficient
    (f) the mean degree of its neighbors
    (g) its distance from the center of the cloud (the mean of the cloud's points).
        This needs no graph: every model, the baseline included, is given the coordinates.

    :param arrays: dict from generate
    :param folds: number of cross validation folds
    :param seed: seed for splitting the folds
    :return: dict name -> mean accuracy, plus n and class1_share
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    label = arrays["label"]
    rows = np.arange(len(label))
    marked_noise = arrays["noise"][rows, arrays["mark"].astype(np.int64)]
    n_points = arrays["mask"].sum(1)

    # distance of the marked point from the mean of the real points of its cloud
    mask = arrays["mask"]
    points = arrays["points"].astype(np.float64)
    center = (points * mask[:, :, None]).sum(1) / np.maximum(n_points, 1)[:, None]
    marked_point = points[rows, arrays["mark"].astype(np.int64)]
    center_distance = np.linalg.norm(marked_point - center, axis=1)

    inputs = {
        "a_degree": arrays["marked_degree"][:, None].astype(np.float64),
        "b1_orc": arrays["marked_orc"][:, None].astype(np.float64),
        "b2_orc_frc": np.stack([arrays["marked_orc"], arrays["marked_frc"]], axis=1).astype(np.float64),
        "c_noise": marked_noise[:, None].astype(np.float64),
        "d_degree_histogram": np.concatenate([arrays["degree_histogram"], n_points[:, None]], axis=1).astype(
            np.float64),
        "e_clustering": arrays["marked_clustering"][:, None].astype(np.float64),
        "f_neighbor_degree": arrays["marked_neighbor_degree"][:, None].astype(np.float64),
        "g_center_distance": center_distance[:, None],
    }

    fold_splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    scores = {"n": int(len(label)), "class1_share": float(label.mean())}
    for name, values in inputs.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        accuracy = cross_val_score(model, values, label, cv=fold_splitter, scoring="accuracy")
        scores[name] = float(accuracy.mean())
    return scores


def check_shapes(arrays, folds=5, seed=0):
    """
    Check whether simple values of the whole cloud can predict the shape

    Trains a logistic regression on each of: mean degree, mean node orc,
    mean node orc and frc, mean noise, degree histogram with the number of
    points, mean clustering coefficient, and the number of points alone.

    Each one is scored twice: on all three shapes (guessing gives 1/3) and
    on ring vs line only (guessing gives 1/2). ring and line only differ at
    the two ends of the line.

    :param arrays: dict from generate("shapes", ...)
    :param folds: number of cross validation folds
    :param seed: seed for splitting the folds
    :return: dict with n, class_shares, "three_shapes" and "ring_vs_line",
        the last two map name -> mean accuracy
    """

    label = arrays["label"]
    mask = arrays["mask"]
    n_points = mask.sum(1)
    mean_noise = (arrays["noise"] * mask).sum(1) / n_points

    inputs = {
        "a_mean_degree": arrays["marked_degree"][:, None].astype(np.float64),
        "b1_mean_orc": arrays["marked_orc"][:, None].astype(np.float64),
        "b2_mean_orc_frc": np.stack([arrays["marked_orc"], arrays["marked_frc"]], axis=1).astype(np.float64),
        "c_mean_noise": mean_noise[:, None].astype(np.float64),
        "d_degree_histogram": np.concatenate([arrays["degree_histogram"], n_points[:, None]], axis=1).astype(
            np.float64),
        "e_mean_clustering": arrays["marked_clustering"][:, None].astype(np.float64),
        "g_point_count": n_points[:, None].astype(np.float64),
    }

    is_ring_or_line = label >= 1
    class_shares = np.bincount(label, minlength=len(SHAPES)) / len(label)
    scores = {"n": int(len(label)), "class_shares": class_shares.tolist(), "three_shapes": {}, "ring_vs_line": {}}
    fold_splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)

    for name, values in inputs.items():
        # all three shapes
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        accuracy = cross_val_score(model, values, label, cv=fold_splitter, scoring="accuracy")
        scores["three_shapes"][name] = float(accuracy.mean())

        # ring vs line only
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        accuracy = cross_val_score(model, values[is_ring_or_line], label[is_ring_or_line], cv=fold_splitter,
                                   scoring="accuracy")
        scores["ring_vs_line"][name] = float(accuracy.mean())
    return scores
