import math
import torch
import torch.nn as nn

def laplacian(adjacency):
    """
    Graph Laplacian L = D - A (the plain, unnormalized one)

    :param adjacency: (B, P, P) bool adjacency
    :return: (B, P, P) float32 Laplacian
    """
    # Turn True/False into 1.0/0.0 -- this is matrix A
    edges = adjacency.to(torch.float32)

    # adding up a row counts the edges of that node (its degree).
    degree = edges.sum(-1)

    # diag_embed puts the degrees on the diagonal of a matrix that is 0
    # everywhere else. This is the matrix D.
    degree_matrix = torch.diag_embed(degree)

    return degree_matrix - edges


@torch.no_grad()
def heat_kernel_exact(adjacency, t):
    """
    Heat kernel exp(-t L) computed with the matrix exponential

    :param adjacency: (B, P, P) bool adjacency
    :param t: diffusion time
    :return: (B, P, P) float32 kernel
    """
    lap = laplacian(adjacency).to(torch.float64)
    kernel = torch.linalg.matrix_exp(-float(t) * lap)

    return kernel.to(torch.float32)


@torch.no_grad()
def laplacian_eigh(adjacency):
    """
    Eigenvalues and eigenvectors of the Laplacian.

    :param adjacency: (B, P, P) bool adjacency
    :return: tuple (evals, evecs):
        evals (B, P), the eigenvalues, with negative values set to 0;
        evecs (B, P, P), the eigenvectors, one per column;
        both float32
    """
    lap = laplacian(adjacency).to(torch.float64)

    # eigh is the eigenvalue solver for symmetric matrices.
    # The Laplacian is symmetric because the adjacency is.
    evals, evecs = torch.linalg.eigh(lap)

    # eigenvalues of a Laplaian are never below 0.
    # rounding errors can still give a tiny negative number so those are set to 0.
    evals = evals.to(torch.float32).clamp(min=0.0)
    return evals, evecs.to(torch.float32)


def heat_kernel_from_eigh(evals, evecs, t):
    """
    Heat kernel built from eigenvalues and eigenvectors

    K_t = V diag(exp(-t lambda)) V^T where the columns of V are the eigenvectors and lambda are the eigenvalues.
    It gives the same kernel as exp(-t L)

    This function keeps gradients so t can be learned

    :param evals: (B, P) Laplacian eigenvalues
    :param evecs: (B, P, P) Laplacian eigenvectors
    :param t: diffusion time, a scalar tensor
    :return: (B, P, P) kernel
    """
    # One weight per eigenvalue: exp(-t * lambda)
    weights = torch.exp(-t * evals)

    # einsum does the whole formula in one step. For every graph b it computes
    #     kernel[b, i, j] = sum over k of evecs[b, i, k] * weights[b, k] * evecs[b, j, k]
    return torch.einsum("bik,bk,bjk->bij", evecs, weights, evecs)


class HeatKernel(nn.Module):
    """
    Heat kernel whose diffusion time t can be learned

    diffusion time must stay positive -- so model does not store t itself.
    It stores a number theta that can be anything and uses
    t = softplus(theta). softplus(x) = log(1 + e^x) is always positive

    :param t_init: starting diffusion time
    :param learn_t: whether t is trained
    """

    def __init__(self, t_init=0.05, learn_t=True):
        super().__init__()

        # We want to start at t = t_init so we need theta that gives softplus(theta) = t_init
        # Solving for theta gives: theta = log(e^t_init - 1)
        theta_init = math.log(math.exp(t_init) - 1.0)

        # nn.Parameter makes theta a value that belongs to model.
        # With learn_t=False it stays fixed during training.
        self.theta = nn.Parameter(torch.tensor(float(theta_init)), requires_grad=learn_t)

    # @property lets us write heat_kernel.t without parentheses as if it were a normal variable.
    @property
    def t(self):
        """
        Current diffusion time

        :return: scalar tensor softplus(theta)
        """
        return nn.functional.softplus(self.theta)

    def forward(self, evals, evecs):
        """
        Compute kernel at current diffusion time

        :param evals: (B, P) Laplacian eigenvalues
        :param evecs: (B, P, P) Laplacian eigenvectors
        :return: (B, P, P) kernel
        """
        return heat_kernel_from_eigh(evals, evecs, self.t)


def log_kernel(kernel, pairs, eps=1e-6):
    """
    Take log(K + eps) / |log eps| on real pairs and put 0 everywhere else

    The division puts the value in [-1, 0]: a pair in different components
    (K = 0) gets exactly -1, a pair with all the heat (K = 1) gets about 0.
    Without it log(K + eps) reaches log(1e-6) = -13.8 on every disconnected
    pair so a heat-bias coupling of 0.04 moves the attention logits as much
    as an edge-bias coupling of 0.5 does; with it, every edge-level input to
    the attention pathways (ORC, FRC / s, the edge indicator and this one)
    lies in [-1, 1] and the couplings of the different pathways are on one
    scale. Dividing by a constant keeps the identity at initialization: the
    coupling is still zero at the start.

    :param kernel: (B, P, P) heat kernel
    :param pairs: (B, P, P) bool mask of real pairs
    :param eps: small number added before the log so we never take log(0)
    :return: (B, P, P) tensor in [-1, 0] on real pairs, 0 elsewhere
    """
    # clamp(min=0.0) sets negative values to 0 (the log of a negative number does not exist)
    # Adding eps then keeps us away from log(0), which would be minus infinity
    log_values = torch.log(kernel.clamp(min=0.0) + eps)

    # |log eps| is the largest magnitude log can reach so dividing by it bounds the result
    scale = -math.log(eps)
    log_values = log_values / scale

    # put 0 on every pair that is not a real pair
    return log_values.masked_fill(~pairs, 0.0)
