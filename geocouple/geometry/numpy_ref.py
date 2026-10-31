import numpy as np


def adjacency_numpy(deta, dphi, radius):
    """
    Build graph of one jet by joining two particles if they are close

    Two particles are joined when their distance dR is less than ``radius``
    (exactly equal does not count). A particle is never joined to itself.

    :param deta: delta eta of each particle, shape (n,)
    :param dphi: delta phi of each particle, shape (n,)
    :param radius: connection radius in dR
    :return: boolean adjacency matrix, shape (n, n)
    """
    deta = np.asarray(deta, dtype=np.float64)
    dphi = np.asarray(dphi, dtype=np.float64)

    # build n by n tables of differences between every pair of particles
    # entry [i, j] is (value of particle i) - (value of particle j)
    eta_difference = deta[:, None] - deta[None, :]
    phi_difference = dphi[:, None] - dphi[None, :]

    # phi is an angle, so it wraps around the circle
    # this line moves every difference into the range -pi to pi, which is the short way around
    phi_difference = (phi_difference + np.pi) % (2 * np.pi) - np.pi

    # sistance squared between every pair
    squared_distance = eta_difference * eta_difference + phi_difference * phi_difference

    # comparing squared values gives the same answer as comparing distances
    adjacency = squared_distance < radius * radius

    # diagonal is each particle paired with itself
    np.fill_diagonal(adjacency, False)
    return adjacency


def adjacency_points_numpy(points, radius):
    """
    Build radius graph of one point cloud, in 2 or 3 dimensions

    Two columns are (delta eta, delta phi) of a jet, and the phi difference
    wraps around the circle (see adjacency_numpy).
    Three columns are the (x, y, z) positions of the atoms of a molecule in Angstrom and the plain Euclidean distance is used.
    Points at exactly ``radius`` are not joined.

    :param points: (n, 2) or (n, 3) array of coordinates
    :param radius: connection radius in the units of the coordinates
    :return: boolean adjacency matrix, shape (n, n)
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError(f"points must be (n, 2) or (n, 3), got {points.shape}")
    if points.shape[1] == 2:
        return adjacency_numpy(points[:, 0], points[:, 1], radius)

    difference = points[:, None, :] - points[None, :, :]
    squared_distance = (difference * difference).sum(-1)
    adjacency = squared_distance < radius * radius
    np.fill_diagonal(adjacency, False)
    return adjacency


def squared_distance_numpy(points):
    """
    Squared distance between every pair of points with the phi wrap for jets

    Two columns are (delta eta, delta phi) and the phi difference wraps around the circle 

    :param points: (n, 2) or (n, 3) array of coordinates
    :return: (n, n) float64 array, zero on the diagonal
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError(f"points must be (n, 2) or (n, 3), got {points.shape}")
    if points.shape[1] == 2:
        eta_difference = points[:, 0][:, None] - points[:, 0][None, :]
        phi_difference = points[:, 1][:, None] - points[:, 1][None, :]
        phi_difference = (phi_difference + np.pi) % (2 * np.pi) - np.pi
        return eta_difference * eta_difference + phi_difference * phi_difference
    difference = points[:, None, :] - points[None, :, :]
    return (difference * difference).sum(-1)


def kt_threshold_points_numpy(points, pt, quantile=0.5, min_neighbors=2, max_neighbors=7, p=-1):
    """
    Build kT threshold graph of one jet

    The pair distance is the generalized kT distance
    d_ij = min(pT_i^(2p), pT_j^(2p)) * dR_ij^2 (p = -1 anti-kT, 0 Cambridge/Aachen, +1 kT)
    p = 0 is dR^2 alone is an adaptive per-jet epsilon graph). 
    Each particle is joined to every other particle whose d_ij is below the ``quantile`` of all
    pair distances in the jet. 
    A particle with fewer than ``min_neighbors`` such partners takes its ``min_neighbors`` closest particles in dR instead.
    A particle with more than ``max_neighbors`` keeps the ``max_neighbors`` with the smallest d_ij. 
    The edges are then made undirected (an edge is kept when either end chose the other so a particle can end up with more than
    ``max_neighbors`` edges

    :param points: (n, 2) array of (delta eta, delta phi)
    :param pt: (n,) transverse momentum of each particle, in the same units for every jet
    :param quantile: quantile of the pair distances used as the connection threshold
    :param min_neighbors: minimum partners guaranteed per particle
    :param max_neighbors: maximum partners a particle may choose
    :param p: exponent of pT in the distance
    :return: boolean adjacency matrix, shape (n, n)
    """
    points = np.asarray(points, dtype=np.float64)
    pt = np.asarray(pt, dtype=np.float64).reshape(-1)
    n = len(points)
    adjacency = np.zeros((n, n), dtype=bool)
    if n <= 1:
        return adjacency
    if len(pt) != n:
        raise ValueError(f"pt has {len(pt)} entries for {n} points")

    squared_distance = squared_distance_numpy(points)
    np.fill_diagonal(squared_distance, np.inf)
    if p == 0:
        distance = squared_distance.copy()
    else:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            pt_power = pt ** (2 * p)
            distance = np.minimum(pt_power[:, None], pt_power[None, :]) * squared_distance

    finite = distance[np.isfinite(distance)]
    if finite.size == 0:
        return adjacency
    cut = np.quantile(finite, quantile)

    for i in range(n):
        neighbors = np.flatnonzero(distance[i] < cut)
        if len(neighbors) < min_neighbors:
            closest = min(min_neighbors, n - 1)
            neighbors = np.argsort(squared_distance[i], kind="stable")[:closest]
        if len(neighbors) > max_neighbors:
            order = np.argsort(distance[i][neighbors], kind="stable")[:max_neighbors]
            neighbors = neighbors[order]
        adjacency[i, neighbors] = True
    np.fill_diagonal(adjacency, False)
    return adjacency | adjacency.T


# Graph constructions the diagnosti -- cache builder and the H4d sweep share.
# A construction is a dict with a "graph" key: {"graph": "radius", "radius": 0.15},
# {"graph": "knn", "k": 8}, {"graph": "complete"} or
# {"graph": "kt", "quantile": 0.5, "p": -1, "min_neighbors": 2, "max_neighbors": 7}.
KT_DEFAULTS = {"quantile": 0.5, "p": -1, "min_neighbors": 2, "max_neighbors": 7}


def kt_settings(kt):
    """
    Fill defaults of a kT-threshold setting dict

    :param kt: dict with any of quantile, p, min_neighbors, max_neighbors
    :return: dict with all four
    """
    settings = dict(KT_DEFAULTS)
    settings.update(kt or {})
    out = {"quantile": float(settings["quantile"]),
           "p": float(settings["p"]),
           "min_neighbors": int(settings["min_neighbors"]),
           "max_neighbors": int(settings["max_neighbors"])
           }
    return out


def construction_name(construction):
    """
    Short name of a construction used for cache folders and result tables

    :param construction: construction dict (see above)
    :return: radius_<r>, knn<k>, complete or kt_q<q>_p<p>_k<min>-<max>
    """
    graph = construction.get("graph", "radius")
    if graph == "radius":
        return f"radius_{float(construction['radius']):g}"
    if graph == "knn":
        return f"knn{int(construction['k'])}"
    if graph == "complete":
        return "complete"
    if graph == "kt":
        s = kt_settings(construction)
        return f"kt_q{s['quantile']:g}_p{s['p']:g}_k{s['min_neighbors']}-{s['max_neighbors']}"
    raise ValueError(f"unknown graph {graph!r}")


def adjacency_for_construction(points, construction, pt=None):
    """
    Build graph of one point cloud under a named construction

    :param points: (n, 2) or (n, 3) coordinates of the real particles
    :param construction: construction dict 
    :param pt: (n,) transverse momenta, needed for the kt threshold graph only
    :return: boolean adjacency matrix, shape (n, n)
    """
    graph = construction.get("graph", "radius")
    if graph == "radius":
        return adjacency_points_numpy(points, construction["radius"])
    if graph == "knn":
        return knn_points_numpy(points, construction["k"])
    if graph == "complete":
        return complete_numpy(len(points))
    if graph == "kt":
        if pt is None:
            raise ValueError("the kt graph needs the particles' pT")
        return kt_threshold_points_numpy(points, pt, **kt_settings(construction))
    raise ValueError(f"unknown graph {graph!r}")


def knn_points_numpy(points, k):
    """
    Build the symmetrized knn graph of one point cloud in 2 or 3 dimensions

    Distances are same as in adjacency_points_numpy (dR with the phi wrap for two columns, Euclidean for three). 
    Each point picks its k closest other points (fewer when the cloud has fewer than k + 1 points) and an
    edge is kept when either end picked the other

    :param points: (n, 2) or (n, 3) array of coordinates
    :param k: number of neighbors per point
    :return: boolean adjacency matrix, shape (n, n)
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError(f"points must be (n, 2) or (n, 3), got {points.shape}")
    n = len(points)
    if points.shape[1] == 2:
        eta_difference = points[:, 0][:, None] - points[:, 0][None, :]
        phi_difference = points[:, 1][:, None] - points[:, 1][None, :]
        phi_difference = (phi_difference + np.pi) % (2 * np.pi) - np.pi
        squared_distance = eta_difference * eta_difference + phi_difference * phi_difference
    else:
        difference = points[:, None, :] - points[None, :, :]
        squared_distance = (difference * difference).sum(-1)
    np.fill_diagonal(squared_distance, np.inf)
    num_neighbors = min(int(k), n - 1)
    adjacency = np.zeros((n, n), dtype=bool)
    if num_neighbors <= 0:
        return adjacency
    # argsort along each row then keep the first num_neighbors columns (the closest other points)
    order = np.argsort(squared_distance, axis=1, kind="stable")[:, :num_neighbors]
    rows = np.repeat(np.arange(n), num_neighbors)
    adjacency[rows, order.reshape(-1)] = True
    return adjacency | adjacency.T


def complete_numpy(n):
    """
    Build complete graph on n nodes

    :param n: number of particles
    :return: boolean adjacency matrix, shape (n, n)
    """
    adjacency = np.ones((n, n), bool)
    np.fill_diagonal(adjacency, False)
    return adjacency


def forman_numpy(adjacency):
    """
    Augmented Forman-Ricci curvature of every edge: 4 - d_i - d_j + 3 * triangles

    :param adjacency: boolean adjacency matrix, shape (n, n)
    :return: edge curvature, shape (n, n), 0 where there is no edge
    """
    edges = adjacency.astype(np.float64)
    degree = edges.sum(1)
    triangles = (edges @ edges) * edges
    curvature = 4.0 - degree[:, None] - degree[None, :] + 3.0 * triangles
    return curvature * edges


def node_frc_numpy(adjacency):
    """
    Mean Forman-Ricci curvature of edges touching each node

    :param adjacency: boolean adjacency matrix, shape (n, n)
    :return: node curvature, shape (n,), 0 for isolated nodes
    """
    curvature = forman_numpy(adjacency)
    degree = adjacency.sum(1)
    mean_curvature = curvature.sum(1) / np.maximum(degree, 1)
    return np.where(degree > 0, mean_curvature, 0.0).astype(np.float32)
