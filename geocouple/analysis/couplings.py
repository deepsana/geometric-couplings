import numpy as np
from scipy.stats import spearmanr


def coupling_vs_zero_ablation(rows, per_head_only=True, scale=None, cost="d_score"):
    """
    Spearman correlation between the size of a coupling and how much it costs
    to turn it off.

    when we turn off a head with a bigger coupling, does the model get worse by more?

    :param rows: rows from run_zero_ablations
    :param per_head_only: if True, only use rows where one single head was
        turned off. If False, also use rows where a whole coupling was turned off.
    :param scale: optional dict {coupling name: typical size (RMS) of its input}.
        If given, we multiply each coupling's size by this number. Then we
        compare couplings by their real effect on the attention logits, not
        by their raw value (see input_rms in analysis/zero_ablation.py).
    :param cost: which cost to use.
        "d_score" = how much the score dropped (accuracy, or minus the mean
                    absolute error for regression). This is the main one.
        "kl"      = how much the outputs changed (KL divergence).
    :return: (spearman rho, p-value, number of points, coupling sizes, zero ablation costs)
    """
    # size of each coupling we turned off
    norms = []
    # how much the score dropped for each one
    costs = []

    for row in rows:
        # leave out the unmodified model row ("none") and the "turn off everything" row ("all")
        if row["encoding"] in ("none", "all"):
            continue

        # only use full zero ablations (scale 0), not the rows where we multiplied
        # the coupling by 0.5, 1.5, 2 and so on. a row with no "scale" counts as scale 0
        if row.get("scale", 0.0) != 0.0:
            continue

        # head < 0 means "the whole coupling". leave those out if we only want single heads
        if per_head_only and row["head"] < 0:
            continue

        # leave out rows that have no coupling size
        if np.isnan(row["coupling_norm"]):
            continue

        # how much to multiply the coupling size by (1.0 = no change)
        factor = 1.0
        if scale is not None and row["encoding"] in scale and scale[row["encoding"]] is not None:
            factor = float(scale[row["encoding"]])
        norms.append(row["coupling_norm"] * factor)

        if cost == "kl":
            costs.append(row["kl"])
        else:
            # d_score is negative when the model gets worse, so the cost is -d_score
            costs.append(-row["d_score"])

    norms = np.array(norms)
    costs = np.array(costs)

    # with fewer than 3 points, a correlation does not mean much
    if len(norms) < 3:
        return np.nan, np.nan, len(norms), norms, costs

    # if every cost (or every size) is the same, there is no order to compare and the
    # correlation is not defined. we return nan before scipy prints a warning
    if np.all(costs == costs[0]) or np.all(norms == norms[0]):
        return np.nan, np.nan, len(norms), norms, costs

    rho, p_value = spearmanr(norms, costs)
    return float(rho), float(p_value), len(norms), norms, costs


def bootstrap_spearman(xs, ys, n_boot=5000, seed=0):
    """
    Find a 95% range for the Spearman correlation of xs and ys with the bootstrap.

    How the bootstrap works:
      1. Pick n random points from the data. The same point can be picked more
         than once. (n = number of points we have)
      2. Compute the correlation on those points.
      3. Repeat this n_boot times.
      4. The middle 95% of all the results is the range (the confidence interval).
    This shows how much rho might change if our data were a little different.

    :param xs: first list of numbers (numpy array)
    :param ys: second list of numbers (numpy array, same length as xs)
    :param n_boot: how many random picks to make
    :param seed: random seed, so we get the same answer every run
    :return: (lower, upper). Returns (nan, nan) if there are fewer than 3 points,
        or if none of the random picks could be used.
    """
    rng = np.random.default_rng(seed)
    n = len(xs)

    # too few points to compute anything useful
    if n < 3:
        return (np.nan, np.nan)

    # the correlation from each random pick
    rhos = []
    for resample_index in range(n_boot):
        # pick n random positions (repeats allowed)
        picks = rng.integers(0, n, n)
        xs_resampled = xs[picks]
        ys_resampled = ys[picks]

        # if every picked x is the same (or every picked y), there is no order
        # to compare, so we can not compute the correlation. we leave this pick out
        if len(np.unique(xs_resampled)) < 2 or len(np.unique(ys_resampled)) < 2:
            continue

        rho = spearmanr(xs_resampled, ys_resampled)[0]
        rhos.append(rho)

    # no pick could be used so there is nothing to report
    if not rhos:
        return (np.nan, np.nan)

    # cut off 2.5% at the bottom and 2.5% at the top, what is left is the middle 95%
    lower = float(np.quantile(rhos, 0.025))
    upper = float(np.quantile(rhos, 0.975))
    return lower, upper


def rescaling_check(rows):
    """
    The rescaling check: does the cost grow step by step as we scale a coupling further from 1?

    For each encoding, we look at every row where the whole coupling was
    changed. That is the zero ablation (scale 0) and the rows where we
    multiplied the coupling by 0.5, 1.5, 2 and so on. Each row gives one point:
      change = how much we changed the coupling = |1 - scale| * coupling size
      cost   = score of the unmodified model - new score
    If a coupling really matters, a bigger change should give a bigger cost.

    We also put the points from all encodings into one list ("pooled"). That
    gives many more points than one encoding alone, so the test is stronger.

    :param rows: rows from run_zero_ablations (they should have a "scale" field)
    :return: dict with two keys:
        "per_encoding": encoding name -> dict with lists "scales", "scores",
            "changes", "costs", and a number "rho"
        "pooled": dict with "rho", "p" and "n" for all the points together
    """
    # the score of the unmodified model (the row with encoding "none")
    clean_score = None
    for row in rows:
        if row["encoding"] == "none":
            clean_score = row["score"]

    # put the rows into groups, one group per encoding
    per_encoding = {}
    for row in rows:
        # leave out the unmodified row, the "all" row, single-head rows (head >= 0)
        # and rows with no coupling size
        if row["encoding"] in ("none", "all") or row["head"] >= 0 or np.isnan(row["coupling_norm"]):
            continue

        # get this encoding's group. setdefault makes a new empty group the first time
        entry = per_encoding.setdefault(row["encoding"], {"scales": [], "scores": [], "changes": [], "costs": []})

        # a row with no "scale" counts as a zero ablation (scale 0)
        row_scale = float(row.get("scale", 0.0))
        size = float(row["coupling_norm"])

        entry["scales"].append(row_scale)
        entry["scores"].append(float(row["score"]))
        entry["changes"].append(abs(1.0 - row_scale) * size)
        entry["costs"].append(float(clean_score - row["score"]))

    # points from every encoding for the pooled test
    all_changes = []
    all_costs = []

    for name, entry in per_encoding.items():
        # add the unmodified model as a point too. at scale 1 nothing changed,
        # so the change is 0 and the cost is 0
        entry["scales"].append(1.0)
        entry["scores"].append(float(clean_score))
        entry["changes"].append(0.0)
        entry["costs"].append(0.0)

        # this encoding's own correlation needs at least 3 different "change" values,
        # and the costs must not all be equal (an unused encoding has the same score
        # at every scale, and then the correlation is not defined)
        if len(set(entry["changes"])) >= 3 and len(set(entry["costs"])) >= 2:
            entry["rho"] = float(spearmanr(entry["changes"], entry["costs"])[0])
        else:
            entry["rho"] = np.nan

        all_changes.extend(entry["changes"])
        all_costs.extend(entry["costs"])

    # pooled test. start with "no result" and fill it in only if we have enough data
    pooled = {"rho": np.nan, "p": np.nan, "n": len(all_changes)}

    # we need at least 3 points, and neither list can have only one value
    if len(all_changes) >= 3 and len(set(all_changes)) >= 2 and len(set(all_costs)) >= 2:
        rho, p_value = spearmanr(all_changes, all_costs)
        pooled = {"rho": float(rho), "p": float(p_value), "n": len(all_changes)}

    return {"per_encoding": per_encoding, "pooled": pooled}


def stack_over_seeds(coupling_dicts, name):
    """
    Take one coupling from every seed and put them together in one 2-D array.

    Each row of the result is one seed. Each column is one entry of the
    coupling (for example, one head).

    :param coupling_dicts: list with one item per seed. Each item is a dict {name: array}.
    :param name: the name of the coupling we want
    :return: array with shape (seeds, entries)
    """
    values = []
    for couplings in coupling_dicts:
        values.append(couplings[name])
    return np.stack(values)


def seed_stability(coupling_dicts):
    """
    For each coupling value, what fraction of seeds have the most common sign (+ or -)?

    How it works:
      1. Get the sign of every value: +1, -1, or 0.
      2. Find the most common sign by adding up the signs. A positive total
         means most seeds are +. A negative total means most seeds are -.
      3. Count the fraction of seeds with that sign.
    We add a tiny number (1e-12) before taking the sign. Then if the signs
    add up to exactly 0 (a tie), the most common sign counts as +.

    Example: 4 seeds with signs [+, +, +, -] gives 3 out of 4 = 0.75.

    :param coupling_dicts: list with one item per seed. Each item is a dict {name: array}.
    :return: dict of coupling name -> array of agreement fractions (one per entry)
    """
    agreement = {}
    for name in coupling_dicts[0]:
        # shape (seeds, entries)
        values = stack_over_seeds(coupling_dicts, name)
        # +1, -1 or 0 for each value
        signs = np.sign(values)

        # add up each column (over the seeds), then take the sign of the total. one sign per entry
        majority_sign = np.sign(signs.sum(0) + 1e-12)

        # for each entry, the fraction of seeds whose sign matches the most common sign
        agreement[name] = (signs == majority_sign).mean(0)
    return agreement


def summarize_across_seeds(coupling_dicts):
    """
    For each coupling, find its average, its standard deviation, and how often
    the seeds have the same sign.

    :param coupling_dicts: list with one item per seed. Each item is a dict {name: array}.
    :return: list of dicts. Each dict has "name", "mean", "std" and "sign_agreement".
    """
    agreement = seed_stability(coupling_dicts)
    rows = []

    for name in coupling_dicts[0]:
        # shape (seeds, entries)
        values = stack_over_seeds(coupling_dicts, name)

        if values.shape[0] > 1:
            # ddof=1 gives the sample standard deviation, which divides by (n - 1) instead of n
            std = values.std(0, ddof=1)
        else:
            # only one seed, so there is no spread. use zeros
            std = np.zeros(values.shape[1])

        rows.append({"name": name, "mean": values.mean(0), "std": std, "sign_agreement": agreement[name]})

    return rows
