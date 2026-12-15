from dataclasses import dataclass
from typing import Optional

import torch

from .frc import forman_edge_curvature, node_curvature_stats
from .graph import complete_graph, knn_graph, num_real, pair_mask, radius_graph
from .heat import laplacian_eigh

# node features each source gives
NODE_DIMS = {"curvature": 3, "frc": 2, "orc": 1, "degree": 1, "clustering": 1}

# edge features names for each source in the same order that `compute_geometry` stacks them
#models/pathways.py makes one learned weight per name and per head
EDGE_NAMES = {"curvature": ["orc", "frc", "edge"],
              "frc": ["frc", "edge"],
              "orc": ["orc", "edge"],
              "degree": ["deg_i", "deg_j", "edge"],
              "clustering": ["clust", "edge"],
              "adjacency": ["edge"]
              }

# edge features each source gives (the length of each list above)
EDGE_DIMS = {}
for source_name, names in EDGE_NAMES.items():
    EDGE_DIMS[source_name] = len(names)


@dataclass
class Geometry:
    """
    Everything computed for one batch of jets

    :param A: (B, P, P) bool, True where particles i and j are connected
    :param pairs: (B, P, P) bool, True where i and j are both real and i != j
    :param node: (B, P, Fn) node features (Fn = number of node features)
    :param edge: (B, Fe, P, P) edge features (Fe = number of edge features)
    :param evals: (B, P) eigenvalues of the graph Laplacian, or None
    :param evecs: (B, P, P) eigenvectors of the graph Laplacian, or None
    """
    A: torch.Tensor
    pairs: torch.Tensor
    node: torch.Tensor
    edge: torch.Tensor
    evals: Optional[torch.Tensor] = None
    evecs: Optional[torch.Tensor] = None


def build_graph(points, mask, graph_type, radius=None, k=None):
    """
    Connect particles of each jet into a graph

    :param points: (B, P, 2) position of each particle, [delta_eta, delta_phi]
    :param mask: (B, P) bool, True for real particles
    :param graph_type: "radius"   connect particles closer than `radius`
                       "complete" connect every real particle to every other
                       "knn"      connect each particle to its k nearest neighbors
    :param radius: the distance cutoff (only for "radius")
    :param k: the number of neighbors (only for "knn")
    :return: (B, P, P) bool, True where two particles are connected
    """
    if graph_type == "radius":
        return radius_graph(points, mask, radius)
    if graph_type == "complete":
        return complete_graph(mask)
    if graph_type == "knn":
        return knn_graph(points, mask, k)
    if graph_type == "kt":
        raise ValueError("kt graph needs every particle's pT and is read from curvature files "
                         "(build them with graph: kt); it cannot be built from points alone")
    raise ValueError(f"unknown graph_type {graph_type!r}")

def center_over_edges(values, edges):
    """
    Subtract each jet's average edge value so the values sum to zero over the jet's edges

    :param values: (B, P, P) one number per pair, zero where there is no edge
    :param edges: (B, P, P) float, 1 where i and j are connected, otherwise 0
    :return: (B, P, P) the centered values, still zero where there is no edge
    """
    # Adjacency is symmetric with a zero diagonal so every undirected edge is
    # counted twice in both the numerator and the denominator and the mean is
    # the plain per edge mean.
    # A jet with no edges gets a count of 1 and a mean of 0, so nothing is divided by zero.
    count = edges.sum(dim=(1, 2)).clamp(min=1.0)   # (B,)
    mean = (values * edges).sum(dim=(1, 2)) / count   # (B,)
    return (values - mean.view(-1, 1, 1)) * edges

@torch.no_grad()
def clustering_coefficients(adjacency):
    """
    Clustering coefficient of every node and of every edge in a batch of graphs

    Node: C_i = 2 T_i / (d_i (d_i - 1)), 0 below degree 2 (as in networkx.clustering)
    Edge: C_ij = t_ij / (min(d_i, d_j) - 1), 0 when the smaller degree is below 2

    :param adjacency: (B, P, P) bool, symmetric with False on the diagonal
    :return: tuple (node (B, P), edge (B, P, P)), both float32 in [0, 1]
    """
    edges = adjacency.to(torch.float32)
    degree = edges.sum(-1)
    edge_triangles = torch.bmm(edges, edges) * edges
    two_triangles = edge_triangles.sum(-1)
    neighbor_pairs = degree * (degree - 1.0)
    node = torch.where(neighbor_pairs > 0, two_triangles / neighbor_pairs.clamp(min=1.0), torch.zeros_like(neighbor_pairs))
    smaller_degree = torch.minimum(degree.unsqueeze(2), degree.unsqueeze(1))
    possible = smaller_degree - 1.0
    edge = torch.where(possible > 0, edge_triangles / possible.clamp(min=1.0), torch.zeros_like(edge_triangles)) * edges
    return node, edge

@torch.no_grad()
def compute_geometry(points, mask, node_source, edge_source, graph_type="radius",
                     radius=None, k=None, adjacency=None, frc_edge=None, orc_edge=None, need_spectrum=False):
    """
    Build graph, node features and edge features for one batch

    If you already have graph or FRC values (for example, loaded from the curvature files),
    pass them in and they will be used as they are or else they are computed here.
    ORC is never computed here, so it must be passed in whenever a source is curvature

    A node's curvature is the average curvature of the edges touching it
    (for FRC we also keep the largest one).

    :param points: (B, P, 2) position of each particle, [delta_eta, delta_phi]
    :param mask: (B, P) bool, True for real particles
    :param node_source: "curvature", "frc" or "degree"
    :param edge_source: "curvature", "frc", "degree" or "adjacency"
    :param graph_type: "radius", "complete" or "knn"
    :param radius: the distance cutoff for the radius graph
    :param k: the number of neighbors for the kNN graph
    :param adjacency: (B, P, P) bool graph you already have, or None to build it
    :param frc_edge: (B, P, P) FRC values you already have, or None to compute them
    :param orc_edge: (B, P, P) ORC values, needed when a source is "curvature"
    :param need_spectrum: if True, also compute the Laplacian eigenvalues and eigenvectors
    :return: a Geometry
    """
    # get graph -- use one passed in or build it
    if adjacency is None:
        adjacency = build_graph(points, mask, graph_type, radius=radius, k=k)

    #  get FRC of every edge -- use the one passed in or compute it
    if frc_edge is None:
        frc_values = forman_edge_curvature(adjacency)[0]
    else:
        frc_values = frc_edge

    pairs = pair_mask(mask) # (B, P, P) real pairs with i != j
    degree = adjacency.sum(-1).to(torch.float32) # (B, P) neighbors per node
    frc_mean, frc_max = node_curvature_stats(frc_values, adjacency)

    # divide by (number of real particles - 1) so that big jets and small jets end up on the same scale
    # scale is never allowed to go below 1, so we never divide by zero
    scale = (num_real(mask) - 1.0).clamp(min=1.0) # (B,)  one number per jet
    node_scale = scale.unsqueeze(1) # (B, 1) lines up with (B, P)
    edge_scale = scale.view(-1, 1, 1) # (B, 1, 1) lines up with (B, P, P)

    degree_norm = degree/ node_scale
    frc_mean_norm = frc_mean/ node_scale
    frc_max_norm = frc_max/ node_scale
    frc_values_norm = frc_values / edge_scale

    # graph as numbers -- 1.0 where there is an edge 0.0 where there is not
    edges = adjacency.to(torch.float32)

    # "curvature" and "orc" sources need ORC and we cannot compute it here
    if node_source in ("curvature", "orc") or edge_source in ("curvature", "orc"):
        if orc_edge is None:
            raise ValueError(f"source '{node_source}' / '{edge_source}' needs precomputed ORC (orc_edge)")

    # node features shape (B, P, Fn)
    if node_source == "curvature":
        orc_mean = node_curvature_stats(orc_edge, adjacency)[0]
        node = torch.stack([orc_mean, frc_mean_norm, frc_max_norm], dim=-1)
    elif node_source == "frc":
        node = torch.stack([frc_mean_norm, frc_max_norm], dim=-1)
    elif node_source == "orc":
        # mean ORC over the node's edges, the same statistic the curvature source uses
        node = node_curvature_stats(orc_edge, adjacency)[0].unsqueeze(-1)
    elif node_source == "degree":
        node = degree_norm.unsqueeze(-1)
    elif node_source == "clustering":
        node = clustering_coefficients(adjacency)[0].unsqueeze(-1)
    else:
        raise ValueError(node_source)

    node = node * mask.unsqueeze(-1) # set features of padding particles to zero

    # edge features, shape (B, Fe, P, P)
    # ORC and FRC are centered over each jet's edges first (see the module
    # docstring): the edge indicator column then carries adjacency on its own.
    if edge_source == "curvature":
        orc_centered = center_over_edges(orc_edge * edges, edges)
        frc_centered = center_over_edges(frc_values_norm * edges, edges)
        edge = torch.stack([orc_centered, frc_centered, edges], dim=1)
    elif edge_source == "frc":
        frc_centered = center_over_edges(frc_values_norm * edges, edges)
        edge = torch.stack([frc_centered, edges], dim=1)
    elif edge_source == "orc":
        orc_centered = center_over_edges(orc_edge * edges, edges)
        edge = torch.stack([orc_centered, edges], dim=1)
    elif edge_source == "degree":
        # degree_i[b, i, j] is the degree of particle i
        # degree_j[b, i, j] is the degree of particle j
        num_particles = adjacency.shape[-1]
        degree_i = degree_norm.unsqueeze(2).expand(-1, -1, num_particles)
        degree_j = degree_i.transpose(1, 2)
        #edge = torch.stack([degree_i * edges, degree_j * edges, edges], dim=1)
        # endpoint degrees are centered over the jet's edges like ORC and
        # FRC are so curv_12 against degree_only changes one thing:
        # what is centered on the edges and not whether it is.
        degree_i_centered = center_over_edges(degree_i * edges, edges)
        degree_j_centered = center_over_edges(degree_j * edges, edges)
        edge = torch.stack([degree_i_centered, degree_j_centered, edges], dim=1)
    elif edge_source == "clustering":
        clustering_edge = clustering_coefficients(adjacency)[1]
        clustering_centered = center_over_edges(clustering_edge, edges)
        edge = torch.stack([clustering_centered, edges], dim=1)
    elif edge_source == "adjacency":
        edge = edges.unsqueeze(1)
    else:
        raise ValueError(edge_source)
    # set features of padding pairs (and of i == j) to zero
    edge = edge * pairs.unsqueeze(1)

    # optional-- eigenvalues and eigenvectors of the graph Laplacian
    evals = None
    evecs = None
    if need_spectrum:
        evals, evecs = laplacian_eigh(adjacency)

    return Geometry(A=adjacency, pairs=pairs, node=node, edge=edge, evals=evals, evecs=evecs)
