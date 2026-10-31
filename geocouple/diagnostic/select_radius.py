import itertools
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

from ..data.cache import one_thread_per_worker
from functools import partial

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from ..geometry.numpy_ref import (adjacency_for_construction, adjacency_points_numpy, complete_numpy,
                                  construction_name, node_frc_numpy)
from ..geometry.orc import node_orc_from_edges, orc_edge_values_graph, orc_edges_for_points, orc_for_edges


def node_curvature_for_jet(points, radius, curvature="frc", complete=False, orc_method="OTD"):
    """
    Compute one curvature number per particle for one jet -- number for a particle is the average curvature of its edges

    :param points: (n, 2) array of (delta eta, delta phi), or (n, 3) atom positions
    :param radius: connection radius in the units of the coordinates (ignored for the complete graph)
    :param curvature: "frc" or "orc"
    :param complete: use the complete graph instead of the radius graph
    :param orc_method: optimal transport solver for ORC
    :return: float32 array (n,)
    """
    n = len(points)

    #build graph
    if complete:
        adjacency = complete_numpy(n)
    else:
        adjacency = adjacency_points_numpy(points, radius)

    # FRC: fast computed straight from the adjacency matrix
    if curvature == "frc":
        return node_frc_numpy(adjacency)

    # ORC: first get the curvature of each edge then average edges of each particle
    if curvature == "orc":
        if complete:
            # every pair (i, j) with i < j is an edge in the complete graph
            src, dst = np.triu_indices(n, k=1)
            complete_graph = nx.complete_graph(n)
            kappa = orc_edge_values_graph(complete_graph, src, dst, method=orc_method)
        else:
            src, dst, kappa = orc_edges_for_points(points, radius, method=orc_method)

        # no edges: every particle gets 0
        if len(src) == 0:
            return np.zeros(n, np.float32)
        return node_orc_from_edges(n, src, dst, kappa)

    raise ValueError(curvature)


def w1_distance(a, b):
    """
    Wasserstein-1 distance between two sets of numbers --it says how different the two sets are. 0 means they look the same.

    :param a: first sample
    :param b: second sample
    :return: the distance, NaN if either sample is empty
    """
    # We cannot compare with an empty set, so return NaN ("not a number").
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return wasserstein_distance(a, b)


def w1_normalized(a, b):
    """
    Wasserstein-1 distance divided by the spread of the numbers

    The spread is the standard deviation of a and b put together and dividing by it gives a score with no units

    :param a: first sample
    :param b: second sample
    :return: the normalized distance, NaN if either sample is empty
    """
    if len(a) == 0 or len(b) == 0:
        return np.nan

    # Put both samples together and measure how spread out they are.
    pooled_std = np.concatenate([a, b]).std()

    if pooled_std > 0:
        return wasserstein_distance(a, b) / pooled_std

    # A spread of 0 means every number is the same, so the distance is 0.
    return 0.0


def pool_values(values, jet_indices):
    """
    Join curvature arrays of the chosen jets into one long array

    :param values: list of 1-D arrays, one per jet
    :param jet_indices: indices of the jets to pool
    :return: 1D array empty if no jets are chosen
    """
    if len(jet_indices) == 0:
        return np.zeros(0)

    chosen = []
    for i in jet_indices:
        chosen.append(values[i])
    return np.concatenate(chosen)


def separation_scores(values, labels, n_particles, bins, min_jets_per_cell=50, classes=None):
    """
    Measure how well curvature values tell the classes apart

    We compute this two ways: using all jets together, and using only jets of similar size (same particle-count bin)

    :param values: list of 1-D arrays of curvature values, one per jet
    :param labels: (N,) class label of each jet
    :param n_particles: (N,) number of particles in each jet
    :param bins: edges of the particle-count bins
    :param min_jets_per_cell: skip a bin unless both classes have this many jets in it
    :param classes: classes to compare (default: all labels present)
    :return: dict with S_sep, S_sep_cond, preserved, S_sep_norm, S_sep_cond_norm and n_pairs_scored
    """
    labels = np.asarray(labels)
    n_particles = np.asarray(n_particles)

    # if no classes were given use every class that appears in the labels
    if classes is None:
        classes = sorted(set(labels.tolist()))

    # Give each jet a bin number based on how many particles it has
    # Example: with bins [10, 20, 30, 40], a jet with 15 particles is in
    # bin 0, one with 25 is in bin 1, and one with 35 is in bin 2
    bin_id = np.digitize(n_particles, bins[1:-1])
    number_of_bins = len(bins) - 1

    # For each class, the positions of the jets that belong to it.
    jets_of_class = {}
    for c in classes:
        jets_of_class[c] = np.flatnonzero(labels == c)

    # One score per pair of classes goes into each of these lists.
    sep = []  # all jets together
    sep_cond = []  # inside size bins
    sep_norm = []  # all jets together, divided by the spread
    sep_cond_norm = [] # inside size bins, divided by the spread

    for class_a, class_b in itertools.combinations(classes, 2):
        jets_a = jets_of_class[class_a]
        jets_b = jets_of_class[class_b]

        # Score 1 -- compare all jets of class a with all jets of class b
        values_a = pool_values(values, jets_a)
        values_b = pool_values(values, jets_b)
        sep.append(w1_distance(values_a, values_b))
        sep_norm.append(w1_normalized(values_a, values_b))

        # Score 2 -- compare inside each size bin, then take a weighted average
        weighted_sum = 0.0
        weighted_sum_norm = 0.0
        total_weight = 0.0
        for bin_index in range(number_of_bins):
            # Jets of each class that fall in this bin
            bin_jets_a = jets_a[bin_id[jets_a] == bin_index]
            bin_jets_b = jets_b[bin_id[jets_b] == bin_index]

            # Skip bin if either class has too few jets in it
            if len(bin_jets_a) < min_jets_per_cell or len(bin_jets_b) < min_jets_per_cell:
                continue

            #bins with more jets count more.=
            weight = len(bin_jets_a) + len(bin_jets_b)
            bin_values_a = pool_values(values, bin_jets_a)
            bin_values_b = pool_values(values, bin_jets_b)
            weighted_sum += weight * w1_distance(bin_values_a, bin_values_b)
            weighted_sum_norm += weight * w1_normalized(bin_values_a, bin_values_b)
            total_weight += weight

        if total_weight > 0:
            sep_cond.append(weighted_sum / total_weight)
            sep_cond_norm.append(weighted_sum_norm / total_weight)
        else:
            # every bin was skipped so there is no score for this pair
            sep_cond.append(np.nan)
            sep_cond_norm.append(np.nan)

    # average over all pairs -- np.nanmean ignores the NaN entries
    sep = np.array(sep)
    sep_cond = np.array(sep_cond)
    mean_sep = np.nanmean(sep)
    mean_sep_cond = np.nanmean(sep_cond)

    # how much of the separation is left after controlling for jet size
    if mean_sep > 0:
        preserved = float(mean_sep_cond / mean_sep)
    else:
        preserved = np.nan

    return {
        "S_sep": float(mean_sep),
        "S_sep_cond": float(mean_sep_cond),
        "preserved": preserved,
        "S_sep_norm": float(np.nanmean(np.array(sep_norm))),
        "S_sep_cond_norm": float(np.nanmean(np.array(sep_cond_norm))),
        "n_pairs_scored": int(np.isfinite(sep_cond).sum()), # pairs that got a real score
    }


def curvatures_for_all_jets(jets, radius, curvature, complete, orc_method, executor=None):
    """
    Compute per-particle curvature of every jet, for one kind of graph

    The results come back in the same order as the jets.

    :param jets: list of (n, 2) or (n, 3) coordinate arrays, one per jet
    :param radius: connection radius (ignored for the complete graph)
    :param curvature: "frc" or "orc"
    :param complete: use the complete graph instead of the radius graph
    :param orc_method: optimal transport solver for ORC
    :param executor: ProcessPoolExecutor to spread the jets over, or None to run here
    :return: list of float32 arrays, one per jet
    """
    # Simple case: no pool of workers, so do the jets one by one right here
    if executor is None:
        jet_values = []
        for points in jets:
            one_result = node_curvature_for_jet(points, radius, curvature,
                                                complete=complete, orc_method=orc_method)
            jet_values.append(one_result)
        return jet_values

    # Parallel case: share the jets between the worker processes

    # partial makes a new function with the settings already filled in.
    # After this, one_jet(points) is all a worker needs to call.
    one_jet = partial(node_curvature_for_jet, radius=radius, curvature=curvature, complete=complete, orc_method=orc_method)

    # map runs one_jet on every jet. It keeps the order of the jets,
    # so the results still line up with the labels.
    # chunksize=16 sends the jets to the workers 16 at a time.
    results = executor.map(one_jet, jets, chunksize=16)
    return list(results)


def node_curvature_for_construction(job, construction, curvature="frc", orc_method="OTD"):
    """
    Compute one curvature number per particle for one jet under a named construction

    :param job: (n, 2) or (n, 3) coordinates of the real particles, or a tuple
        (coordinates, pt) with the (n,) transverse momenta (needed for the kt graph)
    :param construction: construction dict, see geometry.numpy_ref.adjacency_for_construction
    :param curvature: "frc" or "orc"
    :param orc_method: optimal transport solver for ORC
    :return: float32 array (n,)
    """
    pt = None
    if isinstance(job, tuple):
        points, pt = job
    else:
        points = job
    n = len(points)
    adjacency = adjacency_for_construction(points, construction, pt)
    if curvature == "frc":
        return node_frc_numpy(adjacency)
    if curvature == "orc":
        src, dst = np.nonzero(np.triu(adjacency, k=1))
        if len(src) == 0:
            return np.zeros(n, np.float32)
        kappa = orc_for_edges(n, src, dst, method=orc_method)
        return node_orc_from_edges(n, src, dst, kappa)
    raise ValueError(curvature)


def permute_labels_within(labels, cell, rng):
    """
    Shuffle class labels among the jets that share a cell

    :param labels: (N,) class labels
    :param cell: (N,) cell id of every jet (jets with the same id are shuffled together)
    :param rng: numpy Generator
    :return: (N,) shuffled labels
    """
    shuffled = labels.copy()
    for value in np.unique(cell):
        index = np.flatnonzero(cell == value)
        shuffled[index] = labels[index][rng.permutation(len(index))]
    return shuffled


def run_construction_sweep(points, mask, labels, constructions, pt=None, curvature="frc", bins=None, n_boot=0,
                           n_perm=0, seed=0, min_jets_per_cell=50, orc_method="OTD", verbose=True, workers=1):
    """
    Score a list of graph constructions, each against the complete graph and against its own permutation null

    The complete graph is added to the list when it is missing, since every
    excess is read against it. With n_perm > 0 each construction also gets two
    label-permutation nulls on its binned separation S_sep_cond, divided by the
    construction's own observed pooled separation when expressed as a preserved fraction:

    - exact: labels shuffled among jets with the same particle count. Every
      class keeps its size composition inside every bin, so only label-dependent
      separation is removed. This is the null for "structure beyond size".
        on the complete graph, whose curvature is a function of size alone, the shuffle
      changes nothing and the complete graph equals its own null (the check).
    - bin: labels shuffled among all jets of a size bin. Reported for comparison;
      it also removes the within-bin size differences between classes.

    :param points: (N, P, 2) array of [delta_eta, delta_phi] (or (N, P, 3) positions)
    :param mask: (N, P) bool array of real particles
    :param labels: (N,) class label of each jet
    :param constructions: list of construction dicts, for example
        [{"graph": "radius", "radius": 0.15}, {"graph": "knn", "k": 8},
         {"graph": "kt", "quantile": 0.5, "p": -1}, {"graph": "complete"}]
    :param pt: (N, P) transverse momentum of every particle; needed for kt graphs
    :param curvature: "frc" or "orc"
    :param bins: particle-count bin edges (default: quintiles of the particle count)
    :param n_boot: bootstrap resamples for the intervals (0 skips them)
    :param n_perm: permutation draws for the nulls (0 skips them)
    :param seed: seed of the bootstrap and the permutations
    :param min_jets_per_cell: see separation_scores
    :param orc_method: optimal transport solver for ORC
    :param verbose: print one line per construction
    :param workers: number of processes for the curvatures; 1 runs in this process
    :return: DataFrame with one row per construction; bins in table.attrs["bins"]
    """
    num_jets = len(labels)
    labels = np.asarray(labels)
    n_particles = mask.sum(1).astype(int)

    if bins is None:
        quantiles = np.quantile(n_particles, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
        bins = np.unique(np.round(quantiles)).astype(int)
        bins[-1] += 1
    bin_id = np.digitize(n_particles, bins[1:-1])

    # one job per jet: its real particles (and their pT when a kt graph is in the list)
    needs_pt = any(c.get("graph") == "kt" for c in constructions)
    if needs_pt and pt is None:
        raise ValueError("a kt construction needs pt")
    jobs = []
    for i in range(num_jets):
        n = n_particles[i]
        jet_points = np.ascontiguousarray(points[i, :n])
        if needs_pt:
            jobs.append((jet_points, np.ascontiguousarray(pt[i, :n])))
        else:
            jobs.append(jet_points)

    constructions = [dict(c) for c in constructions]
    if not any(c.get("graph") == "complete" for c in constructions):
        constructions.append({"graph": "complete"})

    rng = np.random.default_rng(seed)
    classes = sorted(set(labels.tolist()))
    jets_of_class = []
    for c in classes:
        jets_of_class.append(np.flatnonzero(labels == c))

    executor = None
    if workers > 1:
        one_thread_per_worker()
        context = multiprocessing.get_context("spawn")
        executor = ProcessPoolExecutor(workers, mp_context=context)

    rows = []
    for construction in constructions:
        name = construction_name(construction)
        if verbose:
            print(f"{name}: {curvature} on {num_jets} jets, {workers} workers ...", flush=True)
        one_jet = partial(node_curvature_for_construction, construction=construction, curvature=curvature, orc_method=orc_method)
        if executor is None:
            jet_values = [one_jet(job) for job in jobs]
        else:
            jet_values = list(executor.map(one_jet, jobs, chunksize=16))

        scores = separation_scores(jet_values, labels, n_particles, bins, min_jets_per_cell, classes)
        row = {"construction": name, "graph": construction.get("graph", "radius"),
               "radius": construction.get("radius"), "k": construction.get("k"),
               "kt": construction_name(construction) if construction.get("graph") == "kt" else None,
               "curvature": curvature}
        row.update(scores)

        mean_degrees = []
        for job in jobs:
            jet_points, jet_pt = (job if isinstance(job, tuple) else (job, None))
            if len(jet_points):
                mean_degrees.append(adjacency_for_construction(jet_points, construction, jet_pt).sum(1).mean())
            else:
                mean_degrees.append(0.0)
        row["mean_degree"] = float(np.mean(mean_degrees))

        if n_boot > 0:
            boot_scores = []
            for repeat in range(n_boot):
                index = np.concatenate([rng.choice(j, len(j), replace=True) for j in jets_of_class])
                boot_values = [jet_values[i] for i in index]
                boot = separation_scores(boot_values, labels[index], n_particles[index], bins, min_jets_per_cell, classes)
                boot_scores.append((boot["S_sep_cond"], boot["S_sep_cond_norm"], boot["preserved"]))
            boot_scores = np.array(boot_scores)
            row["S_sep_cond_lo"], row["S_sep_cond_hi"] = np.nanquantile(boot_scores[:, 0], [0.025, 0.975])
            row["S_sep_cond_norm_lo"], row["S_sep_cond_norm_hi"] = np.nanquantile(boot_scores[:, 1], [0.025, 0.975])
            row["preserved_lo"], row["preserved_hi"] = np.nanquantile(boot_scores[:, 2], [0.025, 0.975])

        if n_perm > 0:
            pooled = scores["S_sep"]
            for tag, cell in (("exact", n_particles), ("bin", bin_id)):
                null_cond = []
                for repeat in range(n_perm):
                    shuffled = permute_labels_within(labels, cell, rng)
                    null = separation_scores(jet_values, shuffled, n_particles, bins, min_jets_per_cell, classes)
                    null_cond.append(null["S_sep_cond"])
                null_cond = np.array(null_cond)
                row[f"null_{tag}_cond_mean"] = float(np.nanmean(null_cond))
                row[f"null_{tag}_cond_q975"] = float(np.nanquantile(null_cond, 0.975))
                row[f"null_{tag}_p"] = float((np.sum(null_cond >= scores["S_sep_cond"]) + 1) / (len(null_cond) + 1))
                if pooled > 0:
                    row[f"null_{tag}_preserved_mean"] = float(np.nanmean(null_cond) / pooled)
                    row[f"null_{tag}_preserved_q975"] = float(np.nanquantile(null_cond, 0.975) / pooled)
                else:
                    row[f"null_{tag}_preserved_mean"] = np.nan
                    row[f"null_{tag}_preserved_q975"] = np.nan
            # the quantity H4d correlates with the model's gain: binned separation beyond the construction's own null
            row["excess_over_own_null"] = scores["S_sep_cond"] - row["null_exact_cond_mean"]
            row["above_own_null"] = bool(scores["S_sep_cond"] > row["null_exact_cond_q975"])

        rows.append(row)
        if verbose:
            text = (f"{name:<22s} deg={row['mean_degree']:6.1f}  S_sep={row['S_sep']:.4f}  S_sep_cond={row['S_sep_cond']:.4f}  "
                    f"preserved={row['preserved']:.3f} S_sep_cond_norm={row['S_sep_cond_norm']:.4f}")
            if n_perm > 0:
                text += f"  own null={row['null_exact_cond_mean']:.4f} (q975 {row['null_exact_cond_q975']:.4f})  above={row['above_own_null']}"
            print(text, flush=True)

    if executor is not None:
        executor.shutdown()

    table = pd.DataFrame(rows)
    null_row = table.loc[table.construction == "complete"].iloc[0]
    table["excess_over_complete"] = table["S_sep_cond"] - null_row["S_sep_cond"]
    table["excess_over_complete_norm"] = table["S_sep_cond_norm"] - null_row["S_sep_cond_norm"]
    table.attrs["bins"] = bins.tolist()
    return table


def run_radius_sweep(points, mask, labels, radii, curvature="frc", bins=None, n_boot=0, seed=0, min_jets_per_cell=50, orc_method="OTD", verbose=True, workers=1):
    """
    Score every radius and the complete graph and put the results in a table

    A thin wrapper around run_construction_sweep for the radius choice: one
    radius construction per entry of ``radii``, then the complete graph, no permutation null.

    :param points: (N, P, 2) array of [delta_eta, delta_phi] (or (N, P, 3) positions)
    :param mask: (N, P) bool array of real particles
    :param labels: (N,) class label of each jet
    :param radii: radii to try
    :param curvature: "frc" or "orc"
    :param bins: particle-count bin edges (default: quintiles of the particle count)
    :param n_boot: number of bootstrap resamples for confidence intervals (0 skips them)
    :param seed: seed of the bootstrap
    :param min_jets_per_cell: see separation_scores
    :param orc_method: optimal transport solver for ORC
    :param verbose: print one line per construction
    :param workers: number of processes for the curvatures; 1 runs in this process
    :return: DataFrame with one row per construction (each radius, then "complete")
    """
    constructions = []
    for radius in radii:
        constructions.append({"graph": "radius", "radius": float(radius)})
    constructions.append({"graph": "complete"})
    return run_construction_sweep(points, mask, labels, constructions, curvature=curvature, bins=bins, n_boot=n_boot,
                                  n_perm=0, seed=seed, min_jets_per_cell=min_jets_per_cell, orc_method=orc_method,
                                  verbose=verbose, workers=workers)


def select_radius(df, column="excess_over_complete"):
    """
    Pick radius with highest score above the complete graph

    The default column is the raw W1 score, meant for ORC (see the top of this file)

    :param df: table returned by run_radius_sweep
    :param column: score column to maximize
    :return: the selected radius
    """
    # leave out complete graph since its the baseline and not a radius
    radius_rows = df[df.construction != "complete"]

    # find row with biggest score and return its radius
    best_row = radius_rows[column].idxmax()
    return float(radius_rows.loc[best_row, "radius"])
