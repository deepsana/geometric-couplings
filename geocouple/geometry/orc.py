import sys
import time
import warnings

import networkx as nx
import numpy as np

from .numpy_ref import adjacency_numpy, adjacency_points_numpy

# Remembers if we already showed the torch warning so we show it only once
already_warned = False


def check_no_torch():
    """
    Warn (one time only) if torch was imported before GraphRicciCurvature
    so we only warn when torch is loaded and GraphRicciCurvature is not yet
    """
    global already_warned

    # sys.modules holds every module that has been imported so far.
    torch_loaded = "torch" in sys.modules
    ricci_loaded = "GraphRicciCurvature" in sys.modules

    # The bad case: torch is already here, GraphRicciCurvature is not.
    torch_came_first = torch_loaded and not ricci_loaded

    if torch_came_first and not already_warned:
        already_warned = True
        warnings.warn(
            "torch is loaded in this process. ORC via GraphRicciCurvature may crash. Run ORC in a torch-free process (scripts/build_cache.py).",
            RuntimeWarning, stacklevel=3)


def orc_edge_values_graph(graph, src, dst, alpha=0.5, method="OTD"):
    """
    Compute ORC of the given edges of a networkx graph -- edge number k goes from node src[k] to node dst[k]

    :param graph: networkx graph
    :param src: first node of each edge
    :param dst: second node of each edge
    :param alpha: idleness of the random walk (how much weight stays on the
        node itself; 0.5 means half stays and half goes to the neighbors)
    :param method: optimal transport solver, "OTD" or "Sinkhorn"
    :return: float32 array of curvatures aligned with (src, dst)
    """
    # The check must run befire the import below.
    # The import loads torch (through POT), and after that the check could not tell which came first
    check_no_torch()
    from GraphRicciCurvature.OllivierRicci import OllivierRicci

    # Let the library compute the curvature of every edge in the graph.
    orc = OllivierRicci(graph, alpha=alpha, method=method, proc=1, verbose="ERROR")
    orc.compute_ricci_curvature()

    # library stores each answer on the edge itself. Collect them in the same order as src and dst.
    curvatures = []
    for u, v in zip(src, dst):
        edge_curvature = orc.G[u][v]["ricciCurvature"]
        curvatures.append(edge_curvature)
    return np.array(curvatures, dtype=np.float32)

def orc_edges_for_points(points, radius, alpha=0.5, method="OTD"):
    """
    Build radius graph of one point cloud and compute ORC of every edge

    Works for jets ((n, 2) arrays of delta eta, delta phi) and for molecules
    ((n, 3) arrays of atom positions), see numpy_ref.adjacency_points_numpy.

    :param points: (n, 2) or (n, 3) array of coordinates
    :param radius: connection radius in the units of the coordinates
    :param alpha: idleness of the random walk
    :param method: optimal transport solver, "OTD" or "Sinkhorn"
    :return: tuple (src, dst, kappa) of int16, int16, float32 arrays over the
        undirected edges with src < dst; empty arrays if there is no edge
    """
    adjacency = adjacency_points_numpy(points, radius)
    n = adjacency.shape[0]
    rows, cols = np.triu_indices(n, k=1)
    is_edge = adjacency[rows, cols]
    src = rows[is_edge]
    dst = cols[is_edge]
    if src.size == 0:
        return np.zeros(0, np.int16), np.zeros(0, np.int16), np.zeros(0, np.float32)
    kappa = orc_for_edges(n, src, dst, alpha=alpha, method=method)
    return src.astype(np.int16), dst.astype(np.int16), kappa

def orc_edges_for_jet(deta, dphi, radius, alpha=0.5, method="OTD"):
    """
    Build graph of one jet and compute ORC of every edge

    Two particles are joined by an edge when they are closer than ``radius``

    :param deta: delta eta of each particle, shape (n,)
    :param dphi: delta phi of each particle, shape (n,)
    :param radius: connection radius in dR
    :param alpha: idleness of the random walk
    :param method: optimal transport solver, "OTD" or "Sinkhorn"
    :return: tuple (src, dst, kappa) of int16, int16, float32 arrays over the
        undirected edges with src < dst; empty arrays if the jet has no edge
    """
    # build n by n table that says which particles are joined
    adjacency = adjacency_numpy(deta, dphi, radius)
    n = adjacency.shape[0]

    # list every pair (i, j) with i < j
    # this way each pair shows up once not twice as (i, j) and (j, i).
    rows, cols = np.triu_indices(n, k=1)

    # keep only the pairs that really are edges
    is_edge = adjacency[rows, cols]
    src = rows[is_edge]
    dst = cols[is_edge]

    # if jet has no edges return three empty arrays
    if src.size == 0:
        empty_src = np.zeros(0, np.int16)
        empty_dst = np.zeros(0, np.int16)
        empty_kappa = np.zeros(0, np.float32)
        return empty_src, empty_dst, empty_kappa

    # compute curvature of each edge
    kappa = orc_for_edges(n, src, dst, alpha=alpha, method=method)

    # int16 is a small integer type so tt saves space in the cache
    return src.astype(np.int16), dst.astype(np.int16), kappa

def orc_for_edges(n, src, dst, alpha=0.5, method="OTD"):
    """
    Compute ORC of every edge of a graph given as a list of edges --edge number k goes from node src[k] to node dst[k]

    :param n: number of nodes
    :param src: first node of each edge
    :param dst: second node of each edge
    :param alpha: idleness of the random walk
    :param method: optimal transport solver, "OTD" or "Sinkhorn"
    :return: float32 array of curvatures aligned with (src, dst); empty if there are no edges
    """

    if len(src) == 0: # no edges means nothing to compute
        return np.zeros(0, np.float32)

    # build a networkx graph with nodes 0, 1, ..., n-1 and given edges
    # .tolist() turns numpy numbers into plain Python ints for networkx.
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    edge_pairs = zip(src.tolist(), dst.tolist())
    graph.add_edges_from(edge_pairs)

    return orc_edge_values_graph(graph, src, dst, alpha=alpha, method=method)


def node_orc_from_edges(n, src, dst, kappa):
    """
    Compute one curvature number per node -- average curvature of the edges that touch the node

    :param n: number of nodes
    :param src: first node of each edge
    :param dst: second node of each edge
    :param kappa: curvature of each edge
    :return: float32 array (n,), 0 for isolated nodes (diagnostic convention)
    """
    # for each node we need two things:  the sum of the curvatures of its edges and how many edges it has.
    curvature_sum = np.zeros(n, np.float64)
    edge_count = np.zeros(n, np.float64)

    # np.add.at(total, positions, values) does total[positions] += values,
    # and it works correctly even when a position shows up more than once.
    # Every edge touches two nodes (src and dst) so we add it to both.
    np.add.at(curvature_sum, src, kappa)
    np.add.at(curvature_sum, dst, kappa)
    np.add.at(edge_count, src, 1.0)
    np.add.at(edge_count, dst, 1.0)

    # Average = sum / count.
    # np.maximum(edge_count, 1.0) stops us from dividing by zero. A node with no edges gets 0 / 1 = 0.
    mean_curvature = curvature_sum / np.maximum(edge_count, 1.0)
    return mean_curvature.astype(np.float32)


def time_orc(jets, radius, methods=("OTD", "Sinkhorn"), alpha=0.5):
    """
    Measure how long the ORC computation takes with each solver.

    :param jets: iterable of (deta, dphi) pairs
    :param radius: connection radius in dR
    :param methods: optimal transport solvers to time
    :param alpha: idleness of the random walk
    :return: dict from method to a dict with mean_s, max_s, n_edges_mean,
        n_edges_max and ms_per_edge
    """
    results = {}
    for method in methods:
        seconds = []  # time taken for each jet
        edge_counts = []  # number of edges in each jet

        for deta, dphi in jets:
            # start a stopwatch do the work then stop the stopwatch.
            start = time.perf_counter()
            src, dst, kappa = orc_edges_for_jet(deta, dphi, radius, alpha=alpha, method=method)
            elapsed = time.perf_counter() - start

            seconds.append(elapsed)
            edge_counts.append(len(src))

        seconds = np.array(seconds)
        edge_counts = np.array(edge_counts)

        # Total time in ms divided by the total number of edges
        # max(..., 1) stops us from dividing by zero if there are no edges
        total_edges = max(edge_counts.sum(), 1)
        ms_per_edge = 1000 * seconds.sum() / total_edges

        results[method] = {
            "mean_s": float(seconds.mean()),
            "max_s": float(seconds.max()),
            "n_edges_mean": float(edge_counts.mean()),
            "n_edges_max": int(edge_counts.max()),
            "ms_per_edge": float(ms_per_edge),
        }
    return results
