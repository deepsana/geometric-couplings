import torch
import torch.nn as nn

from ..geometry.heat import HeatKernel, log_kernel
from .coupling import Coupling

ENCODINGS = ("inject", "edge_bias", "value", "heat_bias", "heat_reg") # names of all encodings

class NodeInjection(nn.Module):
    """
    E1: add geometry to each particle's embedding.

    The particle's geometry features go through a small network (MLP), and the
    result times the coupling is added to the embedding.

    :param in_dim: number of node geometry features
    :param embed_dim: size of a particle embedding
    :param hidden: size of the hidden layer
    """

    def __init__(self, in_dim, embed_dim, hidden=64):
        super().__init__()
        # geometry features -> a vector the size of an embedding
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        # one coupling for the whole encoding
        self.coupling = Coupling("inject", 1)

    def forward(self, node, mask):
        """
        The amount to add to each particle's embedding.

        :param node: node features (B, P, in_dim)
        :param mask: particle mask (B, P)
        :return: embedding offset (B, P, embed_dim)
        """
        offset = self.coupling() * self.mlp(node)
        # padded particles get zero
        return offset * mask.unsqueeze(-1)


class EdgeBias(nn.Module):
    """
    E2: add geometry of each particle pair to the attention scores, one number per pair and head.

    "linear" (default): number = sum over k of c_{k,h} * edge_ij[k], with one
        coupling per edge feature k and head h and no other weights.
    "mlp": a small network (like ParT's pair embedding) maps the edge features
        of each pair to one number per head, then one coupling per head multiplies it.
        The 1x1 convolutions run the same small network on every pair (i, j).

    :param in_dim: number of edge geometry features
    :param num_heads: number of attention heads
    :param hidden: hidden channels (mlp only)
    :param form: "linear" or "mlp"
    :param names: name of each edge feature in channel order (linear only). default edge0, edge1, ...
    """

    def __init__(self, in_dim, num_heads, hidden=64, form="linear", names=None):
        super().__init__()
        if form not in ("linear", "mlp"):
            raise ValueError(f"edge_bias_form must be linear or mlp, not {form!r}")
        self.form = form
        self.in_dim = in_dim

        # default names edge0, edge1, ...
        if names is None:
            names = []
            for index in range(in_dim):
                names.append(f"edge{index}")
        # one name per edge feature
        if len(names) != in_dim:
            raise ValueError(f"{len(names)} observable names for {in_dim} edge features")
        self.names = list(names)

        if form == "mlp":
            # edge features of a pair -> one number per head
            self.net = nn.Sequential(
                nn.Conv2d(in_dim, hidden, 1),
                nn.GELU(),
                nn.Conv2d(hidden, hidden, 1),
                nn.GELU(),
                nn.Conv2d(hidden, num_heads, 1),
            )
            # one coupling value per head
            self.coupling = Coupling("edge_bias", num_heads)
        else:
            self.net = None
            # one Coupling per edge feature (edge_bias:orc, edge_bias:frc, ...), each with one value per head
            couplings = []
            for name in self.names:
                couplings.append(Coupling("edge_bias:" + name, num_heads))
            self.couplings = nn.ModuleList(couplings)

    def forward(self, edge, pairs):
        """
        Attention bias from the edge features.

        :param edge: edge features (B, in_dim, P, P)
        :param pairs: mask of real pairs (B, P, P)
        :return: attention bias (B, H, P, P)
        """
        if self.form == "mlp":
            # padding pairs get zero
            bias = self.net(edge) * pairs.unsqueeze(1)
            # shape (1, H, 1, 1) so each head gets its own coupling value
            per_head = self.coupling().view(1, -1, 1, 1)
            return bias * per_head

        # linear: add up coupling_k * feature_k, one feature at a time
        bias = None
        for index, coupling in enumerate(self.couplings):
            # (1, H, 1, 1)
            per_head = coupling().view(1, -1, 1, 1)
            # (B, 1, P, P)
            observable = edge[:, index:index + 1]
            # (B, H, P, P)
            term = per_head * observable
            if bias is None:
                bias = term
            else:
                bias = bias + term

        # padding pairs get zero
        out = bias * pairs.unsqueeze(1)
        return out


class ValueScale(nn.Module):
    """
    E3: multiply the attention value vectors by 1 + c3 * tanh(W node_j).

    c3 starts at 0, so at the start the factor is 1 and nothing changes.

    :param in_dim: number of node geometry features
    :param num_heads: number of attention heads
    :param hidden: size of the hidden layer
    """

    def __init__(self, in_dim, num_heads, hidden=32):
        super().__init__()
        # geometry features of a particle -> one number per head
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_heads),
        )
        # one coupling for the whole encoding
        self.coupling = Coupling("value", 1)

    def forward(self, node, mask):
        """
        The factor for the value vectors.

        :param node: node features (B, P, in_dim)
        :param mask: particle mask (B, P)
        :return: value scale (B, H, P, 1)
        """
        # tanh keeps each number in [-1, 1]. padded particles get zero
        scale = torch.tanh(self.net(node)) * mask.unsqueeze(-1)
        # (B, P, H) -> (B, H, P, 1)
        scale = scale.transpose(1, 2).unsqueeze(-1)
        # 1 means no change. the coupling sets how far the factor moves from 1
        out = 1.0 + self.coupling() * scale
        return out


class HeatBias(nn.Module):
    """
    E4: add the log heat kernel, rescaled to [-1, 0], to the attention scores.

    Each head has its own coupling value. The diffusion time t can be learned.

    :param num_heads: number of attention heads
    :param t_init: starting value of t
    :param learn_t: if True, t is learned during training
    """

    def __init__(self, num_heads, t_init=0.05, learn_t=True):
        super().__init__()
        self.kernel = HeatKernel(t_init, learn_t)
        # one coupling value per head
        self.coupling = Coupling("heat_bias", num_heads)

    def forward(self, evals, evecs, pairs):
        """
        Attention bias from the heat kernel.

        :param evals: eigenvalues of the graph Laplacian
        :param evecs: eigenvectors of the graph Laplacian
        :param pairs: mask of real pairs (B, P, P)
        :return: (attention bias (B, H, P, P), heat kernel K)
        """
        kernel = self.kernel(evals, evecs)
        # log of the kernel, with a head axis added: (B, P, P) -> (B, 1, P, P)
        log_k = log_kernel(kernel, pairs).unsqueeze(1)
        # shape (1, H, 1, 1) so each head gets its own coupling value
        per_head = self.coupling().view(1, -1, 1, 1)
        # the kernel is returned too, so HeatRegularizer can use it without computing it again
        return log_k * per_head, kernel


class HeatRegularizer(nn.Module):
    """
    E5: an extra loss that pulls the embeddings of connected particles together.

    loss = 1/2 sum over edges (i, j) of K_t(i, j) ||z_i - z_j||^2, divided by the number of edges.
    A bigger heat kernel value pulls the two particles together harder.

    :param beta: fixed weight of this loss
    :param t_init: starting value of t (not used with share_kernel)
    :param learn_t: if True, t is learned (not used with share_kernel)
    :param share_kernel: an existing HeatKernel to use, e.g. the one from HeatBias
    """

    def __init__(self, beta=1e-4, t_init=0.05, learn_t=True, share_kernel=None):
        super().__init__()
        self.beta = float(beta)

        # use the shared kernel if given, otherwise make a new one
        if share_kernel is not None:
            self.kernel = share_kernel
        else:
            self.kernel = HeatKernel(t_init, learn_t)

        # fixed at 1, training does not change it
        self.coupling = Coupling("heat_reg", 1, init=1.0)
        self.coupling.value.requires_grad_(False)

    def forward(self, z, A, evals, evecs, K=None):
        """
        The extra loss.

        :param z: particle embeddings (B, P, D)
        :param A: adjacency matrix (B, P, P)
        :param evals: eigenvalues of the graph Laplacian
        :param evecs: eigenvectors of the graph Laplacian
        :param K: heat kernel if already computed, otherwise None
        :return: the loss (scalar tensor)
        """
        if K is None:
            K = self.kernel(evals, evecs)

        # compute in float32 even under mixed precision. in float16, |z_i|^2 becomes inf once |z_i| > 256,
        # and 0 * inf = NaN off the edges, so the loss was NaN (JetSet seed 1, epoch 18, 2026-10-18)
        # this changes only this loss, not the logits
        with torch.autocast(device_type=z.device.type, enabled=False):
            z = z.float()
            K = K.float()

            # kernel values on the edges only, zero everywhere else
            adjacency = A.to(z.dtype)
            edge_weights = K * adjacency

            # squared distance between every pair of embeddings
            # ||z_i - z_j||^2 = |z_i|^2 + |z_j|^2 - 2 z_i . z_j, so we never build a (B, P, P, D) tensor
            # |z_i|^2, shape (B, P)
            squared_norms = (z * z).sum(-1)
            # z_i . z_j, shape (B, P, P)
            dot_products = torch.bmm(z, z.transpose(1, 2))
            squared_distances = squared_norms.unsqueeze(2) + squared_norms.unsqueeze(1) - 2.0 * dot_products

            # number of edges. clamp avoids dividing by zero when there are no edges
            n_edges = adjacency.sum().clamp(min=1.0)

            # rounding can make a squared distance slightly negative, so clip at 0
            weighted_sum = (edge_weights * squared_distances.clamp(min=0.0)).sum()

            out = self.coupling() * self.beta * 0.5 * weighted_sum / n_edges

            return out