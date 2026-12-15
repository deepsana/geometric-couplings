import torch
import torch.nn as nn

from ..geometry.features import EDGE_DIMS, EDGE_NAMES, NODE_DIMS, compute_geometry
from .part_vendored import ParticleTransformer
from .encodings import ENCODINGS, EdgeBias, HeatBias, HeatRegularizer, NodeInjection, ValueScale

# backbone settings (the "ParT-base" setup)
PART_BASE = {"pair_input_dim": 4,
             "use_pre_activation_pair": False,
             "embed_dims": [128, 512, 128],
             "pair_embed_dims": [64, 64, 64],
             "num_heads": 8,
             "num_layers": 8,
             "num_cls_layers": 2,
             "block_params": None,
             "cls_block_params": {"dropout": 0, "attn_dropout": 0, "activation_dropout": 0},
             "fc_params": [],
             "activation": "gelu",
             "trim": False,
             "for_inference": False}


class CoupledParT(nn.Module):
    """
    The ParT backbone plus the encodings that are turned on.

    :param num_features: input features per particle
    :param num_classes: number of classes
    :param encodings: names of the encodings to turn on (from ENCODINGS)
    :param node_source: per-particle geometry features (e.g. "curvature")
    :param edge_source: per-pair geometry features
    :param graph_type: how the graph is built ("radius", "knn", ...)
    :param radius: radius, for graph_type "radius"
    :param knn_k: k, for graph_type "knn"
    :param heat_t_init: starting value of the diffusion time t
    :param learn_heat_t: if True, t is learned during training
    :param heat_reg_beta: fixed weight of the E5 loss
    :param part_kwargs: settings that replace the ones in PART_BASE
    :param allow_missing_orc: if True, use zeros when ORC is not given
    :param edge_bias_form: "linear" (one coupling per edge feature and head) or "mlp" (a small network per pair)
    :param heat_reg_detach: if True, E5 can not change t, so only E4 learns t
    """

    def __init__(self, num_features=17, num_classes=10, encodings=(),
                 node_source="curvature", edge_source="curvature", graph_type="radius",
                 radius=0.1, knn_k=None, heat_t_init=0.05, learn_heat_t=True,
                 heat_reg_beta=1e-4, part_kwargs=None, allow_missing_orc=False, edge_bias_form="linear",
                 heat_reg_detach=False):
        super().__init__()

        # stop if an encoding name does not exist
        unknown = set(encodings) - set(ENCODINGS)
        if unknown:
            raise ValueError(f"unknown encodings {unknown}; valid: {ENCODINGS}")

        self.encodings = tuple(encodings)
        self.node_source = node_source
        self.edge_source = edge_source
        self.graph_type = graph_type
        self.radius = radius
        self.knn_k = knn_k
        self.allow_missing_orc = allow_missing_orc

        # backbone: default settings, then the caller's changes. the trimmer is always off
        part_config = dict(PART_BASE)
        if part_kwargs:
            part_config.update(part_kwargs)
        part_config["trim"] = False
        self.part = ParticleTransformer(input_dim=num_features, num_classes=num_classes,**part_config)

        num_heads = part_config["num_heads"]
        # size of a particle embedding
        embed_dim = part_config["embed_dims"][-1]

        # None means the encoding is off
        self.inject = None
        self.edge_bias = None
        self.value = None
        self.heat_bias = None
        self.heat_reg = None

        # build only the encodings that were asked for
        if "inject" in encodings:
            self.inject = NodeInjection(NODE_DIMS[node_source], embed_dim)
        if "edge_bias" in encodings:
            self.edge_bias = EdgeBias(EDGE_DIMS[edge_source], num_heads, form=edge_bias_form, names=EDGE_NAMES[edge_source])
        if "value" in encodings:
            self.value = ValueScale(NODE_DIMS[node_source], num_heads)
        if "heat_bias" in encodings:
            self.heat_bias = HeatBias(num_heads, heat_t_init, learn_heat_t)
        if "heat_reg" in encodings:
            # if E4 is also on, E4 and E5 share one heat kernel
            shared_kernel = None
            if self.heat_bias is not None:
                shared_kernel = self.heat_bias.kernel
            self.heat_reg = HeatRegularizer(heat_reg_beta, heat_t_init, learn_heat_t, share_kernel=shared_kernel)
        # used by the experiment jetnet_detach_t
        self.heat_reg_detach = heat_reg_detach

        # E4 and E5 need the eigenvalues and eigenvectors of the graph
        self.needs_spectrum = self.heat_bias is not None or self.heat_reg is not None
        # geometry is computed only if at least one encoding is on
        self.needs_geometry = len(self.encodings) > 0

    def geometry(self, points, mask, adjacency=None, frc_edge=None, orc_edge=None):
        """
        The graph geometry the encodings need.

        If a saved graph and its curvature are given, they are used. The loader reads
        the curvature files that match this model's graph type (see paths.cache_files).
        If adjacency is None, the graph is built here. That only works for sources that do not need ORC.

        :param points: (eta, phi) of each particle (B, P, 2)
        :param mask: True for real particles, False for padding (B, P)
        :param adjacency: graph from the curvature files (B, P, P)
        :param frc_edge: Forman-Ricci curvature of each edge (B, P, P)
        :param orc_edge: Ollivier-Ricci curvature of each edge (B, P, P)
        :return: Geometry from compute_geometry, or None if no encoding is on
        """
        if not self.needs_geometry:
            return None

        # with allow_missing_orc, use zeros for ORC when it is not given
        uses_curvature = self.node_source in ("curvature", "orc") or self.edge_source in ("curvature", "orc")
        if orc_edge is None and self.allow_missing_orc and uses_curvature:
            batch_size, num_particles = mask.shape
            orc_edge = torch.zeros(batch_size, num_particles, num_particles, device=mask.device)

        return compute_geometry(points, mask, self.node_source, self.edge_source,
                                graph_type=self.graph_type, radius=self.radius, k=self.knn_k,
                                adjacency=adjacency, frc_edge=frc_edge, orc_edge=orc_edge,
                                need_spectrum=self.needs_spectrum)

    def forward(self, features, vectors, points, mask, adjacency=None, frc_edge=None, orc_edge=None, return_aux=False,
                node_curvature=None, edge_curvature=None):
        """
        Run the model on one batch.

        :param features: particle features (B, 17, P)
        :param vectors: particle four-vectors (B, 4, P)
        :param points: (eta, phi) of each particle (B, P, 2)
        :param mask: True for real particles, False for padding (B, P)
        :param adjacency: graph from the curvature files (B, P, P)
        :param frc_edge: Forman-Ricci curvature of each edge (B, P, P)
        :param orc_edge: Ollivier-Ricci curvature of each edge (B, P, P)
        :param return_aux: if True, also return the E5 loss, the embeddings and the geometry
        :param node_curvature: optional dict {"orc_edge", "frc_edge"} used only for the node
            features of E1 and E3 (for the permutation test on one route)
        :param edge_curvature: optional dict used only for the edge features of E2
        :return: logits (B, num_classes), or (logits, aux dict) if return_aux is True
        """
        part = self.part
        # (B, P) -> (B, 1, P), the shape the backbone expects
        backbone_mask = mask.unsqueeze(1)

        # None if no encoding is on
        geo = self.geometry(points, mask, adjacency, frc_edge, orc_edge)
        # all encodings use the same geometry, unless the permutation test gives
        # E1 and E3 (node) or E2 (edge) different curvature arrays
        node_geo = geo
        edge_geo = geo
        if node_curvature is not None:
            node_geo = self.geometry(points, mask, adjacency, node_curvature.get("frc_edge", frc_edge), node_curvature.get("orc_edge", orc_edge))
        if edge_curvature is not None:
            edge_geo = self.geometry(points, mask, adjacency, edge_curvature.get("frc_edge", frc_edge), edge_curvature.get("orc_edge", orc_edge))

        # the steps below are copied from ParticleTransformer._forward_encoder

        # the trimmer is off, so it removes nothing
        x, v, trimmed_mask, unused_uu = part.trimmer(features, vectors, backbone_mask, None)
        # True where a particle is padding
        padding_mask = ~trimmed_mask.squeeze(1)

        # particle features -> embeddings. padded particles are set to zero
        x = part.embed(x).masked_fill(~trimmed_mask.transpose(1, 2), 0)

        # the backbone's own pair bias U
        attn_mask = None
        if part.pair_embed is not None:
            attn_mask = part.pair_embed(v, uu=None, mask=trimmed_mask)

        value_scale = None
        heat_kernel = None
        if geo is not None:
            # E1: add geometry to the particle embeddings
            if self.inject is not None:
                x = x + self.inject(node_geo.node, mask)

            # E2 and E4: extra attention bias
            extra_bias = None
            if self.edge_bias is not None:
                extra_bias = self.edge_bias(edge_geo.edge, geo.pairs)
            if self.heat_bias is not None:
                heat_bias, heat_kernel = self.heat_bias(geo.evals, geo.evecs, geo.pairs)
                if extra_bias is None:
                    extra_bias = heat_bias
                else:
                    extra_bias = extra_bias + heat_bias

            # add it to the backbone's bias
            if extra_bias is not None:
                if attn_mask is None:
                    attn_mask = extra_bias
                else:
                    attn_mask = attn_mask + extra_bias

            # E3: a factor for the value vectors, given to every block
            if self.value is not None:
                value_scale = self.value(node_geo.node, mask)

        # the transformer blocks, one after another
        for idx, block in enumerate(part.blocks):
            block_mask = None
            if part.block_ids_with_attn_mask[idx]:
                block_mask = attn_mask
            x = block(x, x_cls=None, padding_mask=padding_mask, attn_mask=block_mask, value_scale=value_scale)

        # end of the copied steps

        # one vector per jet, then classify
        x_cls = part._forward_aggregator(x, padding_mask)
        logits = part.fc(x_cls)

        # E5: the extra loss, zero if heat_reg is off
        reg_loss = logits.new_zeros(())
        if self.heat_reg is not None and geo is not None:
            kernel_for_reg = heat_kernel
            # detach so E5 can not change t
            if self.heat_reg_detach and heat_kernel is not None:
                kernel_for_reg = heat_kernel.detach()
            reg_loss = self.heat_reg(x, geo.A, geo.evals, geo.evecs, K=kernel_for_reg)

        if return_aux:
            return logits, {"reg_loss": reg_loss, "embeddings": x, "geometry": geo}

        # save the extra loss on the model so the training code can read it
        self.last_reg_loss = reg_loss
        return logits


def build_model(cfg):
    """
    Make a CoupledParT from the "model" part of a config. Missing settings get their defaults.

    :param cfg: config dict with a "model" entry
    :return: CoupledParT
    """
    model_cfg = cfg["model"]
    return CoupledParT(
        num_features=model_cfg.get("num_features", 17),
        num_classes=model_cfg.get("num_classes", 10),
        encodings=tuple(model_cfg.get("encodings", [])),
        node_source=model_cfg.get("node_source", "curvature"),
        edge_source=model_cfg.get("edge_source", "curvature"),
        graph_type=model_cfg.get("graph_type", "radius"),
        radius=model_cfg.get("radius", 0.1),
        knn_k=model_cfg.get("knn_k"),
        heat_t_init=model_cfg.get("heat_t_init", 0.05),
        learn_heat_t=model_cfg.get("learn_heat_t", True),
        heat_reg_beta=model_cfg.get("heat_reg_beta", 1e-4),
        heat_reg_detach=bool(model_cfg.get("heat_reg_detach", False)),
        edge_bias_form=model_cfg.get("edge_bias_form", "linear"),
        part_kwargs=model_cfg.get("part_kwargs"),
        allow_missing_orc=model_cfg.get("allow_missing_orc", False)
    )