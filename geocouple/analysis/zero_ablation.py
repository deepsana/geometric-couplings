import numpy as np
import torch

from ..data.dataset import to_device
from ..models.coupling import ablate, named_couplings


# fields of every row that go into the .npz file
ROW_FIELDS = ("encoding", "head", "scale", "score", "d_score", "kl", "coupling_norm", "paired_se", "paired_se_step")


def build_step_partners(scales):
    """
    For each scale, the next scale toward 1. It is used for paired_se_step.

    For the scales (0, 0.5, 1.5, 2) this gives {0.0: 0.5, 0.5: 1.0, 1.5: 1.0, 2.0: 1.5}.

    :param scales: the scale factors that were run, 0.0 included
    :return: dict scale -> partner scale
    """
    lows = sorted(s for s in scales if s < 1.0)
    highs = sorted(s for s in scales if s > 1.0)
    partners = {}

    # below 1 the partner is the next larger scale
    for position, scale in enumerate(lows):
        if position + 1 < len(lows):
            partners[scale] = lows[position + 1]
        else:
            partners[scale] = 1.0

    # above 1 the partner is the next smaller scale
    for position, scale in enumerate(highs):
        if position > 0:
            partners[scale] = highs[position - 1]
        else:
            partners[scale] = 1.0
    return partners


def edge_groups(adjacency, index, keep_triangles=False):
    """
    Give every edge of one jet a group number.

    Two edges are in the same group if their two ends have the same pair of
    degrees (d_i, d_j). With keep_triangles=True they must also be in the same
    number of triangles. FRC = (4 - d_i - d_j) + 3 * triangles, so then every
    edge in a group has the same FRC.

    :param adjacency: bool array (P, P) of one jet
    :param index: array (E, 2) with one (i, j) row per edge
    :param keep_triangles: if True, edges of a group also have the same triangle count
    :return: (group number, smaller degree, larger degree, triangle count), each of length E
    """
    n_particles = adjacency.shape[-1]
    degree = adjacency.sum(-1)
    low = torch.minimum(degree[index[:, 0]], degree[index[:, 1]])
    high = torch.maximum(degree[index[:, 0]], degree[index[:, 1]])

    # (A @ A)[i, j] counts the particles connected to both i and j
    connected = adjacency.to(torch.float64)
    common = connected @ connected
    triangles = common[index[:, 0], index[:, 1]].round().long()

    # one number per (low, high) pair. no degree is above n_particles so two pairs never share a number
    group_id = low * (n_particles + 1) + high
    if keep_triangles:
        group_id = group_id * (n_particles + 1) + triangles
    return group_id, low, high, triangles


def permute_curvature_within_jet(batch, which=("orc_edge", "frc_edge"), seed=0, keep_degree=False, keep_triangles=False, movable_only=False):
    """
    Inside each jet, shuffle which edge has which curvature value.

    The edges and the set of values in the jet do not change. Only which edge
    has which value changes. One random order is used for all arrays in
    `which`, so an edge's ORC and FRC move together.

    keep_degree: shuffle only among edges with the same pair of degrees.
    keep_triangles: shuffle only among edges that also have the same triangle count, so FRC can not change.
    movable_only: shuffle freely, but only among the edges that keep_degree can move.
        This lets us compare keep_degree with a shuffle that moves the same number of edges.

    :param batch: jets with "adjacency" (B, P, P) and the edge arrays named in `which`
    :param which: edge arrays to shuffle, e.g. ("orc_edge", "frc_edge")
    :param seed: random seed
    :param keep_degree: see above
    :param keep_triangles: see above (includes keep_degree)
    :param movable_only: see above (ignored when keep_degree or keep_triangles is set)
    :return: copy of the batch with the shuffled arrays
    """
    generator = torch.Generator().manual_seed(seed)
    adjacency = batch["adjacency"]
    n_particles = adjacency.shape[-1]

    # new dict so the original batch does not change
    out = dict(batch)

    # (i, j) and (j, i) are the same edge, so we only look above the diagonal
    upper = torch.triu(torch.ones(n_particles, n_particles, dtype=torch.bool), diagonal=1)

    # copy the arrays this batch has
    present = []
    for key in which:
        if key in batch and batch[key] is not None:
            present.append(key)
            out[key] = batch[key].clone()

    if not present:
        return out

    for b in range(adjacency.shape[0]):
        # one (i, j) row per edge
        index = (adjacency[b] & upper).nonzero(as_tuple=False)
        if len(index) < 2:
            continue

        # order[k] is the edge whose value goes to edge k
        order = torch.randperm(len(index), generator=generator)

        if keep_degree or keep_triangles:
            # shuffle inside each group only
            group_id, unused_low, unused_high, unused_triangles = edge_groups(adjacency[b], index, keep_triangles)
            order = torch.arange(len(index))
            for s in group_id.unique():
                members = (group_id == s).nonzero(as_tuple=True)[0]
                if len(members) > 1:
                    order[members] = members[torch.randperm(len(members), generator=generator)]

        elif movable_only:
            # shuffle freely among the edges whose group has two or more members
            group_id, unused_low, unused_high, unused_triangles = edge_groups(adjacency[b], index, False)
            order = torch.arange(len(index))
            movable = []
            for s in group_id.unique():
                members = (group_id == s).nonzero(as_tuple=True)[0]
                if len(members) > 1:
                    movable.append(members)
            if movable:
                movable = torch.cat(movable)
                order[movable] = movable[torch.randperm(len(movable), generator=generator)]

        for key in present:
            values = out[key]
            edge_values = values[b][index[:, 0], index[:, 1]]
            shuffled = edge_values[order]
            # write both halves so the matrix is still symmetric
            values[b][index[:, 0], index[:, 1]] = shuffled
            values[b][index[:, 1], index[:, 0]] = shuffled

    return out


def curvature_beyond_groups(batch, key="orc_edge", keep_triangles=False):
    """
    On every edge, the curvature minus the mean curvature of its group.

    This is the part of the curvature that a shuffle inside groups can move.
    An edge that is alone in its group gets 0.

    :param batch: jets with "adjacency" (B, P, P) and the edge array `key`
    :param key: edge array to use, e.g. "orc_edge"
    :param keep_triangles: if True, groups also have the same triangle count
    :return: float array (B, P, P), symmetric, 0 where there is no edge
    """
    adjacency = batch["adjacency"]
    values = batch[key]
    n_particles = adjacency.shape[-1]
    upper = torch.triu(torch.ones(n_particles, n_particles, dtype=torch.bool, device=adjacency.device), diagonal=1)
    out = torch.zeros_like(values)

    for b in range(adjacency.shape[0]):
        index = (adjacency[b] & upper).nonzero(as_tuple=False)
        if len(index) == 0:
            continue
        group_id, unused_low, unused_high, unused_triangles = edge_groups(adjacency[b], index, keep_triangles)
        edge_values = values[b][index[:, 0], index[:, 1]]

        left = torch.zeros_like(edge_values)
        for s in group_id.unique():
            members = (group_id == s).nonzero(as_tuple=True)[0]
            left[members] = edge_values[members] - edge_values[members].mean()

        out[b][index[:, 0], index[:, 1]] = left
        out[b][index[:, 1], index[:, 0]] = left
    return out


# permutation tests: (row label, arrays to shuffle, route, keep_degree, keep_triangles, movable_only)
# route "all" = every encoding sees the shuffle, "edge" = only P2, "node" = only P1 and P3
PERMUTATION_TESTS = (("permute:orc", ("orc_edge",), "all", False, False, False),
                     ("permute:frc", ("frc_edge",), "all", False, False, False),
                     ("permute:orc_movable", ("orc_edge",), "all", False, False, True),
                     ("permute:orc_samedeg", ("orc_edge",), "all", True, False, False),
                     ("permute:both", ("orc_edge", "frc_edge"), "all", False, False, False),
                     ("permute:both:P2", ("orc_edge", "frc_edge"), "edge", False, False, False),
                     ("permute:both:P1P3", ("orc_edge", "frc_edge"), "node", False, False, False),
                     ("permute:frc_movable", ("frc_edge",), "all", False, False, True),
                     ("permute:frc_samedeg", ("frc_edge",), "all", True, False, False),
                     ("permute:both_movable", ("orc_edge", "frc_edge"), "all", False, False, True),
                     ("permute:both_samedeg", ("orc_edge", "frc_edge"), "all", True, False, False),
                     ("permute:orc_samedegtri", ("orc_edge",), "all", True, True, False))

# each permutation row is the mean over these seeds (model reliance, Fisher et al. 2019)
PERMUTATION_SEEDS = (0, 1, 2, 3, 4)


def per_jet_score(outputs, labels, task):
    """
    Score of each jet. The mean over jets equals score().

    :param outputs: logits (jets, classes) or regression values (jets,)
    :param labels: true classes or target values
    :param task: "classification" or "regression"
    :return: 1-D array. 1 or 0 for right or wrong, or minus the absolute error
    """
    if task == "regression":
        return -np.abs(outputs.reshape(-1) - labels.reshape(-1))
    return (outputs.argmax(-1) == labels).astype(np.float64)


def permutation_transform(batch, keys, route, seed=0, keep_degree=False, keep_triangles=False, movable_only=False):
    """
    Build the batch for one permutation test.

    :param batch: a batch of jets
    :param keys: edge arrays to shuffle
    :param route: "all", "edge" (P2 only) or "node" (P1 and P3 only)
    :param seed: random seed
    :param keep_degree: see permute_curvature_within_jet
    :param keep_triangles: see permute_curvature_within_jet
    :param movable_only: see permute_curvature_within_jet
    :return: for "all", the batch with shuffled arrays. For "edge" or "node", the batch
        with the real arrays and the shuffled ones in an extra dict under
        "edge_curvature" or "node_curvature"
    """
    permuted = permute_curvature_within_jet(batch, keys, seed=seed, keep_degree=keep_degree, keep_triangles=keep_triangles, movable_only=movable_only)

    if route == "all":
        return permuted

    # keep the real arrays and put the shuffled ones in an extra dict
    out = dict(batch)
    override = {}
    for key in keys:
        if key in permuted and permuted[key] is not None:
            override[key] = permuted[key]

    if route == "edge":
        out["edge_curvature"] = override
    else:
        out["node_curvature"] = override
    return out


def same_degree_fraction(loader, max_jets=None, keep_triangles=False):
    """
    Count how many edges the same-degree shuffle can move and change.

    An edge can move if another edge in its jet is in the same group. Its value
    changes only if the group has more than one value. For ORC, "more than one
    value" means max - min > 1e-6. With keep_triangles=True, "frc_changeable" must be 0.

    :param loader: DataLoader to evaluate on
    :param max_jets: stop once we have at least this many jets (None = all)
    :param keep_triangles: if True, groups also have the same triangle count
    :return: dict with "edges", "movable", "frc_changeable" and "orc_changeable"
    """
    n_edges = 0
    n_movable = 0
    n_changeable = 0
    n_orc_changeable = 0
    n_jets = 0

    for batch in loader:
        if max_jets is not None and n_jets >= max_jets:
            break
        adjacency = batch["adjacency"]
        frc = batch.get("frc_edge")
        orc = batch.get("orc_edge")
        n_particles = adjacency.shape[-1]
        upper = torch.triu(torch.ones(n_particles, n_particles, dtype=torch.bool), diagonal=1)

        for b in range(adjacency.shape[0]):
            index = (adjacency[b] & upper).nonzero(as_tuple=False)
            if len(index) == 0:
                continue
            n_edges += len(index)

            group_id, unused_low, unused_high, unused_triangles = edge_groups(adjacency[b], index, keep_triangles)

            for s in group_id.unique():
                members = (group_id == s).nonzero(as_tuple=True)[0]
                # an edge alone in its group can not move
                if len(members) < 2:
                    continue
                n_movable += len(members)
                if frc is not None:
                    values = frc[b][index[members, 0], index[members, 1]]
                    if len(values.unique()) > 1:
                        n_changeable += len(members)
                if orc is not None:
                    values = orc[b][index[members, 0], index[members, 1]]
                    if float(values.max() - values.min()) > 1e-6:
                        n_orc_changeable += len(members)

        n_jets += adjacency.shape[0]
    return {"edges": n_edges, "movable": n_movable, "frc_changeable": n_changeable, "orc_changeable": n_orc_changeable}


def same_degree_variance(loader, keys=("orc_edge", "frc_edge"), max_jets=None, keep_triangles=False):
    """
    Fraction of the spread of curvature that is left inside the groups.

    0 means the group fixes the curvature, so the shuffle changes nothing.
    1 means the group explains none of the spread.
      left_in_sample: groups and means are taken inside each jet
      left_overall: all jets together, one group per pair of degrees

    :param loader: DataLoader to evaluate on
    :param keys: edge arrays to measure
    :param max_jets: stop once we have at least this many jets (None = all)
    :param keep_triangles: if True, groups also have the same triangle count
    :return: dict key -> {"edges", "left_in_sample", "left_overall"} (nan if the spread is zero)
    """
    # ss = sum of squares
    ss_sample = {}
    ss_group = {}
    # [count, sum, sum of squares] for all edges and for each pair of degrees
    total = {}
    by_pair = {}
    n_jets = 0

    for batch in loader:
        if max_jets is not None and n_jets >= max_jets:
            break
        adjacency = batch["adjacency"]
        n_particles = adjacency.shape[-1]
        upper = torch.triu(torch.ones(n_particles, n_particles, dtype=torch.bool), diagonal=1)

        for b in range(adjacency.shape[0]):
            index = (adjacency[b] & upper).nonzero(as_tuple=False)
            if len(index) == 0:
                continue

            group_id, low, high, triangles = edge_groups(adjacency[b], index, keep_triangles)

            for key in keys:
                if key not in batch or batch[key] is None:
                    continue
                values = batch[key][b][index[:, 0], index[:, 1]].double()

                if key not in ss_sample:
                    ss_sample[key] = 0.0
                    ss_group[key] = 0.0
                    total[key] = [0, 0.0, 0.0]
                    by_pair[key] = {}

                ss_sample[key] += float(((values - values.mean()) ** 2).sum())
                total[key][0] += len(values)
                total[key][1] += float(values.sum())
                total[key][2] += float((values ** 2).sum())

                for s in group_id.unique():
                    members = (group_id == s).nonzero(as_tuple=True)[0]
                    group_values = values[members]
                    ss_group[key] += float(((group_values - group_values.mean()) ** 2).sum())

                    # use the degrees themselves so groups match across jets
                    pair = (int(low[members[0]]), int(high[members[0]]))
                    if keep_triangles:
                        pair = (int(low[members[0]]), int(high[members[0]]), int(triangles[members[0]]))
                    if pair not in by_pair[key]:
                        by_pair[key][pair] = [0, 0.0, 0.0]
                    by_pair[key][pair][0] += len(group_values)
                    by_pair[key][pair][1] += float(group_values.sum())
                    by_pair[key][pair][2] += float((group_values ** 2).sum())

        n_jets += adjacency.shape[0]

    out = {}
    for key in ss_sample:
        count, value_sum, square_sum = total[key]

        # sum of squares around the mean = sum of squares - sum^2 / count
        ss_all = square_sum - value_sum ** 2 / count
        ss_pairs = 0.0
        for pair_count, pair_sum, pair_square_sum in by_pair[key].values():
            ss_pairs += pair_square_sum - pair_sum ** 2 / pair_count

        if ss_sample[key] > 0:
            left_in_sample = ss_group[key] / ss_sample[key]
        else:
            left_in_sample = float("nan")
        if ss_all > 0:
            left_overall = ss_pairs / ss_all
        else:
            left_overall = float("nan")

        out[key] = {"edges": count, "left_in_sample": left_in_sample, "left_overall": left_overall}
    return out


# couplings that multiply a curvature value (P1, the ORC and FRC channels of P2, and P3)
# setting them to 0 gives a row to compare the permutation tests with
CURVATURE_VALUE_COUPLINGS = ("inject", "edge_bias:orc", "edge_bias:frc", "value")

# the same, for one route at a time
ROUTE_COMPARATORS = (("curvature:zero:P2", ("edge_bias:orc", "edge_bias:frc")), ("curvature:zero:P1P3", ("inject", "value")))


@torch.no_grad()
def eval_logits(model, loader, device, max_jets=None, target_scale=None, transform=None):
    """
    Run the model on the data and collect its outputs and the true labels.

    :param model: the model to test
    :param loader: DataLoader
    :param device: "cpu" or "cuda"
    :param max_jets: stop once we have at least this many jets (None = all)
    :param target_scale: (mean, std) of a regression target, to put outputs back in real units
    :param transform: optional function applied to each batch first
    :return: (outputs, labels), both numpy arrays
    """
    model.eval()
    all_logits = []
    all_labels = []
    n_jets = 0

    for batch in loader:
        if max_jets is not None and n_jets >= max_jets:
            break

        if transform is not None:
            batch = transform(batch)

        device_batch = to_device(batch, device)

        # move the extra dicts from permutation_transform to the device too
        extra = {}
        for key in ("node_curvature", "edge_curvature"):
            if key in device_batch and device_batch[key] is not None:
                moved = {}
                for name, value in device_batch[key].items():
                    moved[name] = value.to(device)
                extra[key] = moved

        logits = model(device_batch["features"], device_batch["vectors"], device_batch["points"],
                       device_batch["mask"], adjacency=device_batch["adjacency"],
                       frc_edge=device_batch["frc_edge"], orc_edge=device_batch.get("orc_edge"), **extra)

        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(batch["label"].numpy())
        n_jets += len(batch["label"])

    outputs = np.concatenate(all_logits)

    # real value = normalized value * std + mean
    if target_scale is not None:
        mean, std = target_scale
        outputs = outputs.reshape(-1) * std + mean

    return outputs, np.concatenate(all_labels)


def logsumexp(x):
    """
    log(sum(exp(x))) over the last axis.

    :param x: array of logits
    :return: array like x, with size 1 on the last axis
    """
    # subtract the largest value first so exp does not overflow
    largest = x.max(-1, keepdims=True)
    shifted = x - largest
    total = np.exp(shifted).sum(-1, keepdims=True)
    return largest + np.log(total)


def mean_kl(logits_p, logits_q):
    """
    Mean KL(p || q) over jets, where p and q are the softmax of the logits.
    0 means the same, bigger means more different.

    :param logits_p: reference logits (jets, classes)
    :param logits_q: other logits, same shape
    :return: float
    """
    # log(softmax(x)) = x - logsumexp(x)
    log_p = logits_p - logsumexp(logits_p)
    log_q = logits_q - logsumexp(logits_q)

    kl_per_jet = (np.exp(log_p) * (log_p - log_q)).sum(-1)
    return float(kl_per_jet.mean())


def accuracy(logits, labels):
    """
    Fraction of jets where the top guess is the true class.

    :param logits: array (jets, classes)
    :param labels: true class indices
    :return: float in [0, 1]
    """
    guesses = logits.argmax(-1)
    return float((guesses == labels).mean())


def score(outputs, labels, task):
    """
    Accuracy for classification, minus the mean absolute error for regression.

    :param outputs: logits (jets, classes) or regression values (jets,)
    :param labels: true classes or target values
    :param task: "classification" or "regression"
    :return: float
    """
    if task == "regression":
        errors = np.abs(outputs.reshape(-1) - labels.reshape(-1))
        return -float(errors.mean())
    return accuracy(outputs, labels)


@torch.no_grad()
def input_rms(model, loader, device, n_batches=4):
    """
    Typical size (root mean square) of the input each per-head coupling multiplies.

    Inputs have very different sizes, so we multiply |c| by this before
    comparing couplings or using the 0.05 "unused" cutoff.

    :param model: CoupledParT
    :param loader: batches from the split the zero ablations use
    :param device: "cpu" or "cuda"
    :param n_batches: number of batches to use
    :return: dict "edge_bias:<name>" or "heat_bias" -> RMS. Empty if the model has no geometry
    """
    from ..geometry.features import EDGE_NAMES
    from ..geometry.heat import log_kernel

    model.eval()

    # sum of squares and number of pairs for each key
    sums = {}
    counts = {}

    for index, batch in enumerate(loader):
        if index >= n_batches:
            break
        b = to_device(batch, device)

        geo = model.geometry(b["points"], b["mask"], b["adjacency"], b["frc_edge"], b.get("orc_edge"))
        if geo is None:
            break

        # True for real (not padding) pairs
        pairs = geo.pairs
        n_pairs = float(pairs.sum())

        if model.edge_bias is not None:
            for channel, name in enumerate(EDGE_NAMES[model.edge_source]):
                key = f"edge_bias:{name}"
                values = geo.edge[:, channel][pairs].float()
                sums[key] = sums.get(key, 0.0) + float((values ** 2).sum())
                counts[key] = counts.get(key, 0.0) + n_pairs

        # the heat coupling multiplies the log heat kernel
        if model.heat_bias is not None:
            kernel = model.heat_bias.kernel(geo.evals, geo.evecs)
            values = log_kernel(kernel, pairs)[pairs].float()
            sums["heat_bias"] = sums.get("heat_bias", 0.0) + float((values ** 2).sum())
            counts["heat_bias"] = counts.get("heat_bias", 0.0) + n_pairs

    rms = {}
    for key in sums:
        # max(..., 1.0) avoids dividing by zero
        rms[key] = float(np.sqrt(sums[key] / max(counts[key], 1.0)))
    return rms


def predictions_for_pairing(outputs, task):
    """
    What paired_se_between compares. The predicted class for classification,
    the raw outputs for regression.

    :param outputs: logits (jets, classes) or regression values (jets,)
    :param task: "classification" or "regression"
    :return: 1-D array
    """
    if task == "regression":
        return outputs.reshape(-1)
    return outputs.argmax(-1)


def paired_se_between(pred_a, pred_b, labels, task):
    """
    Standard error of the score difference between two models on the same jets.

    Classification: SE = sqrt(n10 + n01 - (n10 - n01)^2 / N) / N, where n10 is the
    number of jets only a gets right and n01 the number only b gets right.
    Regression: SE = std(|err_b| - |err_a|) / sqrt(N).

    :param pred_a: predictions of model a (from predictions_for_pairing)
    :param pred_b: predictions of model b
    :param labels: true classes or target values
    :param task: "classification" or "regression"
    :return: float
    """
    n = len(labels)
    if n == 0:
        return float("nan")

    if task == "regression":
        # std needs at least two values
        if n < 2:
            return float("nan")
        error_a = np.abs(pred_a - labels.reshape(-1))
        error_b = np.abs(pred_b - labels.reshape(-1))
        change = error_b - error_a
        return float(change.std(ddof=1) / np.sqrt(n))

    right_a = pred_a == labels
    right_b = pred_b == labels
    n10 = float((right_a & ~right_b).sum())
    n01 = float((~right_a & right_b).sum())
    inside = n10 + n01 - (n10 - n01) ** 2 / n
    # rounding can make this slightly negative
    return float(np.sqrt(max(inside, 0.0)) / n)


def paired_se(clean_outputs, outputs, labels, task):
    """
    paired_se_between for the unmodified model and a changed model.

    :param clean_outputs: outputs of the unmodified model
    :param outputs: outputs after the zero ablation or scaling
    :param labels: true classes or target values
    :param task: "classification" or "regression"
    :return: float
    """
    pred_clean = predictions_for_pairing(clean_outputs, task)
    pred_changed = predictions_for_pairing(outputs, task)
    return paired_se_between(pred_clean, pred_changed, labels, task)


def output_shift(clean_outputs, outputs, task):
    """
    How much the outputs changed. Mean KL for classification, mean squared
    difference for regression.

    :param clean_outputs: outputs of the unmodified model
    :param outputs: outputs of the changed model
    :param task: "classification" or "regression"
    :return: float
    """
    if task == "regression":
        difference = outputs.reshape(-1) - clean_outputs.reshape(-1)
        return float((difference ** 2).mean())
    return mean_kl(clean_outputs, outputs)


def per_class_accuracy(logits, labels, num_classes):
    """
    Accuracy for each class.

    :param logits: array (jets, classes)
    :param labels: true class indices
    :param num_classes: number of classes
    :return: array of length num_classes. nan for a class with no jets
    """
    preds = logits.argmax(-1)
    accuracies = []

    for class_index in range(num_classes):
        is_class = labels == class_index
        if is_class.any():
            accuracies.append((preds[is_class] == class_index).mean())
        else:
            accuracies.append(np.nan)

    return np.array(accuracies)


def coupling_groups(couplings):
    """
    Group couplings by the part of the name before ":".
    For example "edge_bias:orc" and "edge_bias:frc" are in the group "edge_bias".

    :param couplings: dict from named_couplings
    :return: dict prefix -> coupling names, only for groups with more than one member
    """
    groups = {}
    for name in couplings:
        prefix = name.split(":")[0]
        groups.setdefault(prefix, []).append(name)

    multi = {}
    for prefix, names in groups.items():
        if len(names) > 1:
            multi[prefix] = names
    return multi


def encoding_label(names, couplings):
    """
    Label of a zero ablation row. "all" if every coupling is in it, the name if
    there is one, the group prefix if the names form one group, and otherwise
    the names joined with "+".

    :param names: couplings turned off together
    :param couplings: dict from named_couplings
    :return: str
    """
    if len(names) == len(couplings):
        return "all"
    if len(names) == 1:
        return names[0]

    for prefix, members in coupling_groups(couplings).items():
        if sorted(members) == sorted(names):
            return prefix

    return "+".join(names)


def zero_ablation_targets(couplings, per_head):
    """
    List what to turn off. First each coupling, then each group, then each head
    (if per_head), then all couplings together (if there is more than one).

    :param couplings: dict from named_couplings
    :param per_head: also turn off single heads
    :return: list of (coupling names, heads). heads is None for the whole coupling
    """
    targets = []

    for name in couplings:
        targets.append(([name], None))

    for members in coupling_groups(couplings).values():
        targets.append((list(members), None))

    if per_head:
        for name, coupling in couplings.items():
            n_heads = coupling.value.numel()
            if n_heads > 1:
                for head in range(n_heads):
                    targets.append(([name], [head]))

    if len(couplings) > 1:
        targets.append((list(couplings), None))

    return targets


def run_zero_ablations(model, loader, device, max_jets=None, per_head=True, num_classes=10, out_path=None, task="classification", target_scale=None, scales=(0.5, 1.5, 2.0)):
    """
    Run the zero ablations, the rescaling and the permutation tests. One row per change.

    The first row is the unmodified model. Each permutation row is the mean over
    PERMUTATION_SEEDS, and each seed is also saved as "<label>#s<k>".

    :param model: trained model
    :param loader: DataLoader
    :param device: "cpu" or "cuda"
    :param max_jets: most jets to use (None = all)
    :param per_head: also turn off single heads
    :param num_classes: number of classes (1 for regression)
    :param out_path: optional .npz path for the rows
    :param task: "classification" or "regression"
    :param target_scale: (mean, std) of the regression target
    :param scales: factors for the rescaling. () to leave it out
    :return: list of row dicts with keys encoding, head (-1 = whole coupling), scale
        (0 = zero ablation, 1 = unmodified), score, d_score, kl, coupling_norm,
        paired_se, paired_se_step and per_class_d_acc
    """
    # the unmodified model
    clean_logits, labels = eval_logits(model, loader, device, max_jets, target_scale)
    clean_acc = score(clean_logits, labels, task)

    # no per-class accuracy for regression
    if task == "regression":
        num_classes = 0
    clean_per_class = per_class_accuracy(clean_logits, labels, num_classes)

    rows = [{"encoding": "none",
             "head": -1,
             "scale": 1.0,
             "score": clean_acc,
             "d_score": 0.0,
             "kl": 0.0,
             "coupling_norm": np.nan,
             "paired_se": 0.0,
             "paired_se_step": 0.0,
             "per_class_d_acc": np.zeros(num_classes)}]

    # predictions of whole-coupling rows by (encoding, scale), for paired_se_step
    step_predictions = {}

    # list of (coupling names, heads or None, scale)
    couplings = named_couplings(model)
    targets = []

    for names, heads in zero_ablation_targets(couplings, per_head):
        targets.append((names, heads, 0.0))

    for name in couplings:
        for factor in scales:
            targets.append(([name], None, float(factor)))

    for members in coupling_groups(couplings).values():
        for factor in scales:
            targets.append((list(members), None, float(factor)))

    for names, heads, factor in targets:
        # ablate() puts the trained values back at the end of the with block
        with ablate(model, names, heads, scale=factor):
            logits, pass_labels = eval_logits(model, loader, device, max_jets, target_scale)
        assert np.array_equal(np.asarray(pass_labels), np.asarray(labels)), "the loader changed its order between passes"
        acc = score(logits, labels, task)

        # size of what was changed. L2 norm for whole couplings, |c| for one head
        if heads is None:
            squared_sum = 0.0
            for name in names:
                squared_sum += float((couplings[name].value ** 2).sum())
            norm = float(np.sqrt(squared_sum))
            head = -1
        else:
            norm = float(couplings[names[0]].value[heads[0]].abs())
            head = heads[0]

        # a single-head row always uses its coupling's own name
        if heads is None:
            encoding = encoding_label(names, couplings)
        else:
            encoding = names[0]

        per_class_change = per_class_accuracy(logits, labels, num_classes) - clean_per_class

        rows.append({"encoding": encoding,
                     "head": head,
                     "scale": factor,
                     "score": acc,
                     "d_score": acc - clean_acc,
                     "kl": output_shift(clean_logits, logits, task),
                     "coupling_norm": norm,
                     "paired_se": paired_se(clean_logits, logits, labels, task),
                     "paired_se_step": float("nan"),
                     "per_class_d_acc": per_class_change})

        if head == -1:
            step_predictions[(encoding, float(factor))] = predictions_for_pairing(logits, task)

    # permutation tests only make sense if the batches have curvature values
    first_batch = next(iter(loader))
    has_curvature = "orc_edge" in first_batch and first_batch["orc_edge"] is not None

    same_degree = {}
    if has_curvature:
        same_degree = same_degree_fraction(loader, max_jets)
        print(f"same-degree shuffle: {same_degree['movable']} of {same_degree['edges']} edges can move, "
              f"{same_degree['frc_changeable']} can change FRC, {same_degree['orc_changeable']} can change ORC")

        with_triangles = same_degree_fraction(loader, max_jets, keep_triangles=True)
        for name in ("movable", "frc_changeable", "orc_changeable"):
            same_degree["tri_" + name] = with_triangles[name]
        print(f"same-degree-and-triangle shuffle: {same_degree['tri_movable']} of {same_degree['edges']} edges can move, "
              f"{same_degree['tri_frc_changeable']} can change FRC (must be 0), {same_degree['tri_orc_changeable']} can change ORC")

    if has_curvature:
        clean_per_jet = per_jet_score(clean_logits, labels, task)
        for label, keys, route, keep_degree, keep_triangles, movable_only in PERMUTATION_TESTS:
            draws_per_jet = []
            draws_kl = []
            draws_per_class = []
            for perm_seed in PERMUTATION_SEEDS:
                # default arguments keep this loop's values. without them every transform would use the last loop step
                def transform(batch, keys=keys, route=route, keep_degree=keep_degree, keep_triangles=keep_triangles, movable_only=movable_only, perm_seed=perm_seed):
                    return permutation_transform(batch, keys, route, seed=perm_seed, keep_degree=keep_degree, keep_triangles=keep_triangles, movable_only=movable_only)

                logits, unused_labels = eval_logits(model, loader, device, max_jets, target_scale, transform=transform)
                acc = score(logits, labels, task)
                per_class_change = per_class_accuracy(logits, labels, num_classes) - clean_per_class
                draws_per_jet.append(per_jet_score(logits, labels, task))
                draws_kl.append(output_shift(clean_logits, logits, task))
                draws_per_class.append(per_class_change)

                # one row per seed
                rows.append({"encoding": f"{label}#s{perm_seed}",
                             "head": -1,
                             "scale": 1.0,
                             "score": acc,
                             "d_score": acc - clean_acc,
                             "kl": draws_kl[-1],
                             "coupling_norm": float("nan"),
                             "paired_se": paired_se(clean_logits, logits, labels, task),
                             "paired_se_step": float("nan"),
                             "per_class_d_acc": per_class_change})

            # mean over seeds. the SE uses per-jet differences, so it includes jet noise and shuffle noise
            difference = np.mean(draws_per_jet, axis=0) - clean_per_jet
            n = len(difference)
            if n > 1:
                se = float(difference.std(ddof=1) / np.sqrt(n))
            else:
                se = float("nan")
            rows.append({"encoding": label,
                         "head": -1,
                         "scale": 1.0,
                         "score": clean_acc + float(difference.mean()),
                         "d_score": float(difference.mean()),
                         "kl": float(np.mean(draws_kl)),
                         "coupling_norm": float("nan"),
                         "paired_se": se,
                         "paired_se_step": float("nan"),
                         "per_class_d_acc": np.mean(draws_per_class, axis=0)})

    # set the curvature-value couplings to 0, all together and for each route
    comparators = [("curvature:zero", CURVATURE_VALUE_COUPLINGS)] + list(ROUTE_COMPARATORS)
    for comparator_label, comparator_names in comparators:
        # keep only the couplings this model has
        comparator = []
        for name in comparator_names:
            if name in couplings:
                comparator.append(name)
        if len(comparator) == 0 or not has_curvature:
            continue

        with ablate(model, comparator, None, scale=0.0):
            logits, unused_labels = eval_logits(model, loader, device, max_jets, target_scale)
        acc = score(logits, labels, task)
        rows.append({"encoding": comparator_label,
                     "head": -1,
                     "scale": 0.0,
                     "score": acc,
                     "d_score": acc - clean_acc,
                     "kl": output_shift(clean_logits, logits, task),
                     "coupling_norm": float("nan"),
                     "paired_se": paired_se(clean_logits, logits, labels, task),
                     "paired_se_step": float("nan"),
                     "per_class_d_acc": per_class_accuracy(logits, labels, num_classes) - clean_per_class})

    # paired_se_step for each scaled whole-coupling row
    step_partner = build_step_partners((0.0,) + tuple(float(s) for s in scales))
    clean_predictions = predictions_for_pairing(clean_logits, task)
    for row in rows:
        if row["head"] != -1 or row["encoding"] == "none":
            continue

        # permutation rows (scale 1) have no partner
        partner_scale = step_partner.get(float(row["scale"]))
        if partner_scale is None:
            continue

        if partner_scale == 1.0:
            partner = clean_predictions
        else:
            partner = step_predictions.get((row["encoding"], partner_scale))
        # curvature-zero rows have no partner row
        if partner is None:
            continue

        own = step_predictions[(row["encoding"], float(row["scale"]))]
        row["paired_se_step"] = paired_se_between(own, partner, labels, task)

    for row in rows:
        print(f"{row['encoding']:<28s} head={row['head']:>2d}  scale={row['scale']:.2f}  score={row['score']:.4f} d_score={row['d_score']:+.4f}  shift={row['kl']:.3e}  |c|={row['coupling_norm']:.3f}")

    if out_path is not None:
        # one array per field
        columns = {}
        for field in ROW_FIELDS:
            column = []
            for row in rows:
                column.append(row[field])
            columns[field] = np.array(column)

        # per_class_d_acc is an array in each row, so stack them into 2-D
        per_class_rows = []
        for row in rows:
            per_class_rows.append(row["per_class_d_acc"])

        # saved as same_degree_edges, same_degree_movable, same_degree_tri_movable and so on
        extra = {}
        for key in same_degree:
            extra["same_degree_" + key] = same_degree[key]

        np.savez(out_path, clean_acc=clean_acc, labels=labels, **columns, per_class_d_acc=np.stack(per_class_rows), **extra)

    return rows
