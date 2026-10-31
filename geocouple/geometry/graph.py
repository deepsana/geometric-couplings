import math
import torch

def pairwise_dr2(points, mask=None):
    """
    Squared distance for every pair of points

    For two particles: dR^2 = (difference in eta)^2 + (difference in phi)^2
    For two atoms (three coordinates): the normal squared straight-line distance.

    :param points: (B, P, 2) tensor of [delta_eta, delta_phi], or (B, P, 3) of [x, y, z]
    :param mask: (B, P) bool tensor of real particles, or None
    :return: (B, P, P) float tensor; if a mask is giventhe value is +inf for every pair that has a padded particle in it
    """
    # three coordinates
    # these are (x, y, z) positions of atoms so we use the normal straight-line distance.
    # no angle wrapping is needed like for jets
    if points.shape[-1] == 3:
        difference = points.unsqueeze(2) - points.unsqueeze(1)
        dr2 = (difference * difference).sum(-1)
        if mask is not None:
            both_real = mask.unsqueeze(1) & mask.unsqueeze(2)
            dr2 = dr2.masked_fill(~both_real, float("inf"))
        return dr2

    # two coordinates, (eta, phi) of particles
    eta = points[..., 0]
    phi = points[..., 1]

    # We want "particle i minus particle j" for every pair (i, j) unsqueeze adds an axis of size 1:
    #   eta.unsqueeze(2) has shape (B, P, 1) -> eta of particle i
    #   eta.unsqueeze(1) has shape (B, 1, P) -> eta of particle j
    # When torch subtracts them it stretches both to (B, P, P) so position [b, i, j] of the result is eta[b, i] - eta[b, j]
    eta_difference = eta.unsqueeze(2) - eta.unsqueeze(1)
    phi_difference = phi.unsqueeze(2) - phi.unsqueeze(1)

    # Two particles that are almost a full turn apart are really close to each other
    # This line moves every difference into the range -pi to pi which is the short way around the circle
    phi_difference = torch.remainder(phi_difference + math.pi, 2 * math.pi) - math.pi

    dr2 = eta_difference * eta_difference + phi_difference * phi_difference

    if mask is not None:
        # A pair only counts if both of its particles are real.
        # For all other pairs we write "infinity" as the distance so a padded particle is never close to anything
        both_real = mask.unsqueeze(1) & mask.unsqueeze(2)
        dr2 = dr2.masked_fill(~both_real, float("inf"))
    return dr2


def pair_mask(mask):
    """
    The pairs (i, j) that are allowed to have an edge.
    A pair is allowed when both particles are real and i is not j.

    :param mask: (B, P) bool tensor of real particles
    :return: (B, P, P) bool tensor
    """
    max_particles = mask.shape[1]

    # True where i == j (a particle paired with itself).
    identity = torch.eye(max_particles, dtype=torch.bool, device=mask.device)

    # same unsqueeze trick as in pairwise_dr2
    #   mask.unsqueeze(1) at [b, i, j] says if particle j is real
    #   mask.unsqueeze(2) at [b, i, j] says if particle i is real
    j_is_real = mask.unsqueeze(1)
    i_is_real = mask.unsqueeze(2)
    not_same_particle = ~identity
    return j_is_real & i_is_real & not_same_particle


@torch.no_grad()
def radius_graph(points, mask, radius):
    """
    Radius graph: connect every two particles that are closer than `radius`

    Particles i and j get an edge when all of these are true:

    - dR^2 < radius^2 (strictly smaller, so a pair that is exactly `radius`
      apart is not connected; the diagnostic does the same)
    - both particles are real
    - i is not j

    The edges have no direction: if i is connected to j, then j is connected
    to i. A particle with nothing close to it just gets no edges. That is
    allowed, as in the diagnostic.

    :param points: (B, P, 2) tensor of [delta_eta, delta_phi]
    :param mask: (B, P) bool tensor of real particles
    :param radius: how close two particles must be (in dR) to be connected
    :return: (B, P, P) bool adjacency
    """
    dr2 = pairwise_dr2(points, mask)
    # We compare squared distances, so no square root is needed.
    return (dr2 < radius * radius) & pair_mask(mask)


@torch.no_grad()
def complete_graph(mask):
    """
    Complete graph: every pair of real particles is connected.

    This is the diagnostic's "null" graph (the plain baseline)

    :param mask: (B, P) bool tensor of real particles
    :return: (B, P, P) bool adjacency
    """
    return pair_mask(mask)


@torch.no_grad()
def knn_graph(points, mask, k):
    """
    k nearest neighbor graph: connect each particle to its k closest particles (in dR)

    The result is made symmetric: if i picked j or j picked i, both are
    connected to each other.
    This graph is used for ablations (experiments that swap one part of the method to see how much it matters)

    :param points: (B, P, 2) tensor of [delta_eta, delta_phi]
    :param mask: (B, P) bool tensor of real particles
    :param k: number of neighbors per particle
    :return: (B, P, P) bool adjacency
    """
    batch_size, max_particles = mask.shape
    identity = torch.eye(max_particles, dtype=torch.bool, device=mask.device)

    #distance between every pair of particles
    dr2 = pairwise_dr2(points, mask)

    # a particle is at distance 0 from itself so it would always
    # pick itself as its closest neighbor. Setting that distance to infinity stops this.
    dr2 = dr2.masked_fill(identity, float("inf"))

    #a particle cannot have more neighbors than there are other particles
    num_neighbors = min(k, max_particles - 1)

    #for every particle, get the positions of its num_neighbors  closest particles.
    # topk normally returns the largest values
    # largest=False makes it return the smallest ones.
    # Shape: (B, P, num_neighbors)
    neighbor_index = dr2.topk(num_neighbors, dim=-1, largest=False).indices

    #  start with a table that is all False then write True at [b, i, j] for every j in particle i's neighbor list
    adjacency = torch.zeros(batch_size, max_particles, max_particles, dtype=torch.bool, device=mask.device)
    adjacency.scatter_(2, neighbor_index, True)

    # if a real particle has fewer than k real neighbors topk fills the rest of its list with padded particles-- remove those edges here.
    adjacency = adjacency & pair_mask(mask)

    # make  edges go both ways. transpose(1, 2) swaps i and j, so "or" keeps an edge if i picked j OR j picked i
    return adjacency | adjacency.transpose(1, 2)


def degree(adjacency):
    """
    Degree of every particle: how many edges (neighbors) it has

    :param adjacency: (B, P, P) bool tensor
    :return: (B, P) float32 tensor
    """
    # Adding up a row of True/False counts the Trues in it.
    return adjacency.sum(-1).to(torch.float32)


def num_real(mask):
    """
    Number of real particles in each jet

    :param mask: (B, P) bool tensor of real particles
    :return: (B,) float32 tensor
    """
    # Adding up the mask counts the real particles.
    return mask.sum(-1).to(torch.float32)
