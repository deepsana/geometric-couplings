import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np

from .. import paths
from ..geometry.numpy_ref import adjacency_points_numpy, complete_numpy, forman_numpy, knn_points_numpy, kt_settings, kt_threshold_points_numpy
from ..geometry.orc import orc_for_edges
from .sources import count_entries, dataset_of, read_source

# Settings shared by all the jets handled in one process.
# init_worker fills this in, and curvature_for_one_jet reads it.
worker_settings = {}

THREAD_VARIABLES = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]


def one_thread_per_worker():
    """
    Make every worker process single-threaded

    numpy and the OT solver inside GraphRicciCurvature start one BLAS / OpenMP
    thread per core in every process. With 32 workers on a many-core box that
    is thousands of threads fighting for the cores, and the pool runs no faster
    than one process (seen on the lab box: 57 ms per jet with 32 workers, which
    is the single-core rate). The pool is already parallel over jets, so one
    thread per worker is right. Spawned workers inherit the environment, so
    this is called in the parent just before the pool starts.
    """
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"


def init_worker(radius, with_orc, alpha, method, graph_type="radius", k=None, kt=None):
    """
    Save curvature settings in this process

    This runs once in each worker process when it starts and after that a job only needs to carry one jet, not the settings as well

    :param radius: radius of the constituent graph
    :param with_orc: also compute ORC
    :param alpha: ORC idleness parameter
    :param method: optimal transport method passed to GraphRicciCurvature
    :param graph_type: radius, knn, complete or kt
    :param k: number of neighbors for a kNN graph
    :param kt: kT-threshold settings for a kt graph (see geometry.numpy_ref.kt_settings)
    """
    worker_settings["radius"] = radius
    worker_settings["with_orc"] = with_orc
    worker_settings["alpha"] = alpha
    worker_settings["method"] = method
    worker_settings["graph_type"] = graph_type
    worker_settings["k"] = k
    worker_settings["kt"] = kt


def curvature_for_one_jet(job):
    """
    Find edges of one jet's graph, and FRC and ORC of each edge

    :param job: (n, 2) or (n, 3) array of the coordinates of the jet's real particles, or a
        tuple (coordinates, pt) with the (n,) transverse momenta for the kt graph
    :return: tuple (src, dst, frc, orc); orc is None when ORC s switched off
    """
    jet_pt = None
    if isinstance(job, tuple):
        jet_points, jet_pt = job
    else:
        jet_points = job

    # build table that says which particles are joined
    graph_type = worker_settings.get("graph_type", "radius")
    if graph_type == "knn":
        adjacency = knn_points_numpy(jet_points, worker_settings["k"])
    elif graph_type == "complete":
        adjacency = complete_numpy(len(jet_points))
    elif graph_type == "kt":
        if jet_pt is None:
            raise ValueError("the kt graph needs the particles' pT")
        adjacency = kt_threshold_points_numpy(jet_points, jet_pt, **kt_settings(worker_settings["kt"]))
    else:
        adjacency = adjacency_points_numpy(jet_points, worker_settings["radius"])

    # list edges
    # table has every edge twice, as [i, j] and [j, i]. np.triu keeps only the part above the diagonal, so each edge is listed once, with src < dst.
    upper_half = np.triu(adjacency, k=1)
    src, dst = np.nonzero(upper_half)

    # FRC of every pair, then pick out the values for our edges.
    frc_table = forman_numpy(adjacency)
    frc = frc_table[src, dst]

    # ORC of each edge only if it is switched on (this is the slow part)
    orc = None
    if worker_settings["with_orc"]:
        orc = orc_for_edges(len(jet_points), src, dst, alpha=worker_settings["alpha"], method=worker_settings["method"])

    return src, dst, frc, orc


def compute_curvatures(points, mask, radius, with_orc=True, alpha=0.5, method="OTD", workers=1, chunksize=16,
                       graph_type="radius", k=None, kt=None, pt=None):
    """
    Compute graph and edge curvatures of every jet

    The edges of all jets are returned in long arrays, one jet after the other

    :param points: array (N, P, 2) of delta_eta, delta_phi, or (N, P, 3) of atom positions
    :param mask: bool array (N, P), True for real particles
    :param radius: radius of the constituent graph
    :param with_orc: also compute ORC (the slow part, about 65 ms per jet)
    :param alpha: ORC idleness parameter
    :param method: optimal transport method passed to GraphRicciCurvature
    :param workers: number of processes; 1 runs in this process
    :param chunksize: jets sent to a worker at a time
    :param graph_type: radius, knn, complete or kt
    :param k: number of neighbors for a kNN graph
    :param kt: kT-threshold settings for a kt graph
    :param pt: (N, P) transverse momentum of every particle; needed for the kt graph only
    :return: dict with edge_offsets, edge_src, edge_dst, frc and, if with_orc, orc
    """
    if graph_type == "knn" and k is None:
        raise ValueError("graph_type knn needs k")
    if graph_type == "kt" and pt is None:
        raise ValueError("graph_type kt needs the particles' pt")
    # make one job per jet.
    # A job is the coordinates of the jet's real particles (plus their pT for the kt graph)
    # The real particles come first, so we keep the first n_particles and drop the padding
    jobs = []
    for i in range(len(points)):
        n_particles = int(mask[i].sum())
        jet_points = np.ascontiguousarray(points[i, :n_particles])
        if graph_type == "kt":
            jobs.append((jet_points, np.ascontiguousarray(pt[i, :n_particles])))
        else:
            jobs.append(jet_points)

    # run the jobs
    if workers > 1:
        # Use several processes at once to go faster "spawn" starts each worker as a fresh Python process
        # We use ProcessPoolExecutor and not multiprocessing.Pool because
        # GraphRicciCurvature starts its own helper processes for each graph and a Pool worker is not allowed to do that
        one_thread_per_worker()
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context, initializer=init_worker,
                                 initargs=(radius, with_orc, alpha, method, graph_type, k, kt)) as executor:
            # map runs the function on every job and keeps the results in order
            results = list(executor.map(curvature_for_one_jet, jobs, chunksize=chunksize))
    else:
        # Just one process: set the settings here and do the jobs one by one
        init_worker(radius, with_orc, alpha, method, graph_type, k, kt)
        results = []
        for job in jobs:
            results.append(curvature_for_one_jet(job))

    #join results of all jets into long arrays
    # Each list starts with an empty array so np.concatenate still works when there are no jets at all
    edge_offsets = [0]
    all_src = [np.zeros(0)]
    all_dst = [np.zeros(0)]
    all_frc = [np.zeros(0)]
    all_orc = [np.zeros(0)]
    for src, dst, frc, orc in results:
        # This jet's edges end where the last jet's ended plus its own count
        previous_end = edge_offsets[-1]
        edge_offsets.append(previous_end + len(src))

        all_src.append(src)
        all_dst.append(dst)
        all_frc.append(frc)
        if with_orc:
            all_orc.append(orc)

    # turn lists into arrays using small number types to save space
    curvatures = {"edge_offsets": np.array(edge_offsets, dtype=np.int64),
                      "edge_src": np.concatenate(all_src).astype(np.int16),
                      "edge_dst": np.concatenate(all_dst).astype(np.int16),
                      "frc": np.concatenate(all_frc).astype(np.int16)}
    if with_orc:
        curvatures["orc"] = np.concatenate(all_orc).astype(np.float16)
    return curvatures


def build_curvature_file(root_path, out_path, radius, entries=None, max_events=None, with_orc=True, alpha=0.5, method="OTD", workers=1, overwrite=False,
                         graph_type="radius", k=None, kt=None):
    """
    Write curvature file for one .root file (layout at the top of this file)

    The file is first written under a temporary name and renamed at the end.
    This way, if the job is stopped in the middle, no half-written file is
    left behind under the real name.

    :param root_path: input source file (JetClass .root, or a prepared JetNet / QM9 / JetSet split file)
    :param out_path: output .h5 path
    :param radius: radius of the constituent graph
    :param entries: which .root entries to use; None uses the first max_events (or all)
    :param max_events: number of jets when entries is None (None uses every jet)
    :param with_orc: also compute ORC
    :param alpha: ORC idleness parameter
    :param method: optimal transport method passed to GraphRicciCurvature
    :param workers: number of processes for the curvatures
    :param overwrite: if False, an existing file is kept as is
    :param graph_type: radius, knn, complete or kt
    :param k: number of neighbors for a kNN graph
    :param kt: kT-threshold settings for a kt graph (quantile, p, min_neighbors, max_neighbors)
    :return: out_path
    """
    # if file is already there and we should not replace it, stop
    if os.path.exists(out_path) and not overwrite:
        return out_path

    # decide which jets (entries) to use
    if entries is None:
        n_jets = count_entries(root_path)
        if max_events is not None:
            n_jets = min(n_jets, max_events)
        # Entries 0, 1, 2, ..., n_jets - 1
        entries = np.arange(n_jets)

    # Make sure entries are whole numbers in sorted order
    entries = np.asarray(entries, dtype=np.int64)
    entries = np.sort(entries)

    # read jets and compute their curvatures
    jets = read_source(root_path, entries)
    # the kt graph needs each particle's pT: vectors hold (px, py, pz, E) per particle
    pt = None
    if graph_type == "kt":
        vectors = jets["vectors"]
        pt = np.hypot(vectors[:, 0, :], vectors[:, 1, :])
    curvatures = compute_curvatures(jets["points"], jets["mask"], radius, with_orc, alpha, method, workers,
                                    graph_type=graph_type, k=k, kt=kt, pt=pt)

    # make sure the output folder exists --if out_path has no folder part, use the current folder (".")
    out_folder = os.path.dirname(out_path)
    if not out_folder:
        out_folder = "."
    os.makedirs(out_folder, exist_ok=True)

    # write everything to a temporary file
    temp_path = out_path + ".tmp"
    with h5py.File(temp_path, "w") as h5_file:
        h5_file.create_dataset("entries", data=entries)
        for key, values in curvatures.items():
            h5_file.create_dataset(key, data=values)

        h5_file.attrs["source"] = paths.source_for_cache(root_path)
        h5_file.attrs["dataset"] = dataset_of(root_path)
        h5_file.attrs["graph_type"] = str(graph_type)
        h5_file.attrs["radius"] = float(radius)
        if k is None:
            h5_file.attrs["k"] = 0
        else:
            h5_file.attrs["k"] = int(k)
        if graph_type == "kt":
            for name, value in kt_settings(kt).items():
                h5_file.attrs[f"kt_{name}"] = value
        h5_file.attrs["max_particles"] = int(jets["mask"].shape[1])
        h5_file.attrs["has_orc"] = bool(with_orc)
        if with_orc:
            h5_file.attrs["orc_method"] = method
            h5_file.attrs["orc_alpha"] = float(alpha)

    os.replace(temp_path, out_path)
    return out_path
