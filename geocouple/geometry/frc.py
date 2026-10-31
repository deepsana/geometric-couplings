import torch

@torch.no_grad()
def forman_edge_curvature(adjacency):
    """
    Compute Forman-Ricci curvature of every edge in a batch of graphs.

    :param adjacency: (B, P, P) bool adjacency matrix.
         It must be symmetric ([i, j] equals [j, i]) and have False on the diagonal (no node is joined to itself)
    :return: tuple (kappa, degree, triangles)
        kappa      (B, P, P) float32, the curvature, with 0 where there is no edge
        degree     (B, P), number of edges of each node
        triangles  (B, P, P), for each edge, the number of neighbors its two
                   ends share (0 where there is no edge)
    """
    edges = adjacency.to(torch.float32)
    degree = edges.sum(-1) # degree of each node = number of 1s in its row

    # torch.bmm multiplies the matrices of each graph in the batch.
    # (edges times edges)[i, j] counts the nodes that are neighbors of both
    # i and j. If i and j are also joined, each of those shared neighbors
    # makes a triangle with them. Multiplying by edges sets the count to 0
    # for pairs that are not joined.
    triangles = torch.bmm(edges, edges) * edges

    # for every pair [i, j]
    # degree.unsqueeze(2) has shape (B, P, 1): the degree of node i.
    # degree.unsqueeze(1) has shape (B, 1, P): the degree of node j.
    kappa = 4.0 - degree.unsqueeze(2) - degree.unsqueeze(1) + 3.0 * triangles

    # Keep value only where there is an edge -- everything else becomes 0.
    kappa = kappa * edges
    return kappa, degree, triangles

@torch.no_grad()
def node_curvature_stats(kappa, adjacency):
    """
    For each node compute average and largest curvature of its edges

    Nodes with no edges get 0 for both (the diagnostic and the old code do
    the same). Values of kappa where there is no edge are ignored.

    :param kappa: (B, P, P) edge curvature
    :param adjacency: (B, P, P) bool adjacency matrix
    :return: tuple (mean, max), each of shape (B, P) and float32
    """
    degree = adjacency.sum(-1).to(torch.float32)  #degree of each node = how many edges it has.

    # ~adjacency is True where there is no edge
    # masked_fill puts a chosen value in those places.

    # Average: put 0 where there is no edge add up each row and divide by the number of edges.
    # clamp(min=1.0) stops us from dividing by zero for nodes with no edges (their sum is 0, so their average is 0).
    kappa_on_edges = kappa.masked_fill(~adjacency, 0.0)
    mean_curvature = kappa_on_edges.sum(-1) / degree.clamp(min=1.0)

    # Largest-- put minus infinity where there is no edge so those places can never be the largest value in a row
    max_curvature = kappa.masked_fill(~adjacency, float("-inf")).max(-1).values

    # a node with no edges would end up with minus infinity -- give it 0 instead
    max_curvature = torch.where(degree > 0, max_curvature, torch.zeros_like(max_curvature))

    return mean_curvature, max_curvature
