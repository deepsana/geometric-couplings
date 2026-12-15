import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve

from ..data.datasets import DATASETS

CLASS_NAMES = DATASETS["jetclass"]["class_names"]
REJECTION_TARGETS = DATASETS["jetclass"]["rejection_targets"]
ALL_TPRS = (0.5, 0.7, 0.99, 0.995) # signal efficiencies (TPRs) where we report the rejection


def softmax(logits):
    """
    Turn each row of logits into probabilities that add up to 1.

    :param logits: array (jets, classes)
    :return: probabilities, same shape
    """
    # subtract the largest value in each row so np.exp does not overflow. the answer is the same
    shifted = logits - logits.max(1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(1, keepdims=True)


def background_rejection(probs, labels, signal_idx, background_idx=0, tprs=ALL_TPRS):
    """
    Background rejection (1 / FPR) at each target signal efficiency (TPR).

    :param probs: class probabilities (jets, classes)
    :param labels: true class of each jet
    :param signal_idx: index of the signal class
    :param background_idx: index of the background class
    :param tprs: target TPRs
    :return: dict TPR -> rejection (nan if either class has no jets)
    """
    # keep only signal and background jets
    selected = (labels == signal_idx) | (labels == background_idx)
    selected_labels = labels[selected]
    n_signal = (selected_labels == signal_idx).sum()
    n_background = (selected_labels == background_idx).sum()

    # with no signal or no background jets there is nothing to compute
    if selected.sum() == 0 or n_signal == 0 or n_background == 0:
        rejections = {}
        for tpr in tprs:
            rejections[tpr] = np.nan
        return rejections

    # score = p_signal / (p_signal + p_background). np.clip avoids dividing by zero
    signal_prob = probs[selected, signal_idx]
    background_prob = probs[selected, background_idx]
    score = signal_prob / np.clip(signal_prob + background_prob, 1e-12, None)

    # ROC curve with 1 for signal and 0 for background
    is_signal = (selected_labels == signal_idx).astype(int)
    fpr, tpr_curve, thresholds = roc_curve(is_signal, score)

    # for each target TPR, take the first point on the curve that reaches it and read the FPR there
    rejections = {}
    for tpr in tprs:
        index = np.searchsorted(tpr_curve, tpr, side="left")
        # do not go past the end of the curve
        index = min(index, len(fpr) - 1)
        if fpr[index] > 0:
            rejections[tpr] = float(1.0 / fpr[index])
        else:
            # no background jet passes, so the rejection is infinite
            rejections[tpr] = float("inf")
    return rejections


def compute_metrics(logits, labels, class_names=CLASS_NAMES, background=None, rejection_targets=None):
    """
    All classification scores: overall accuracy, macro AUROC, and accuracy and rejections per class.

    :param logits: model outputs (jets, classes)
    :param labels: true class of each jet
    :param class_names: class names, in label order
    :param background: name of the background class (default: the first class)
    :param rejection_targets: dict signal class -> working point TPR
        (default: JetClass's targets for JetClass, otherwise none)
    :return: dict with
        task         "classification"
        accuracy     overall accuracy
        n            number of jets
        auroc_macro  macro AUROC (nan if it can not be computed)
        per_class    class name -> {accuracy, n, rej_at_50, rej_at_70, rej_at_99,
                     rej_at_99.5, and rej_part_wp, rej_part_wp_tpr if the class has a working point}
    """
    if background is None:
        background = class_names[0]
    if rejection_targets is None:
        if list(class_names) == CLASS_NAMES:
            rejection_targets = REJECTION_TARGETS
        else:
            rejection_targets = {}
    background_index = list(class_names).index(background)

    # probabilities and the predicted class
    probs = softmax(np.asarray(logits, dtype=np.float64))
    labels = np.asarray(labels)
    preds = probs.argmax(1)

    metrics = {"task": "classification", "accuracy": float(accuracy_score(labels, preds)), "n": int(len(labels))}

    # sklearn raises ValueError when it can not compute AUROC (e.g. a class has no jets), then we save nan
    try:
        if len(class_names) == 2:
            # sklearn's multi_class option does not take two columns
            # with two classes, the macro AUROC equals the AUROC of p1 (used by the synthetic datasets)
            auroc = roc_auc_score(labels, probs[:, 1])
        else:
            auroc = roc_auc_score(labels, probs, multi_class="ovr", average="macro", labels=list(range(len(class_names))))
        metrics["auroc_macro"] = float(auroc)
    except ValueError:
        metrics["auroc_macro"] = float("nan")

    per_class = {}
    for class_index, class_name in enumerate(class_names):
        # accuracy on the jets of this class
        is_class = labels == class_index
        if is_class.any():
            class_accuracy = float((preds[is_class] == class_index).mean())
        else:
            class_accuracy = float("nan")

        # rejection of the background for this class. the background class itself has none
        if class_name == background:
            rejections = {}
        else:
            rejections = background_rejection(probs, labels, class_index, background_index)

        entry = {"accuracy": class_accuracy, "n": int(is_class.sum())}

        # keys like "rej_at_50" or "rej_at_99.5"
        for tpr, rejection in rejections.items():
            # 0.5 -> 50.0, 0.995 -> 99.5
            percent = int(tpr * 1000) / 10
            # :g leaves out a trailing ".0"
            entry[f"rej_at_{percent:g}"] = rejection

        # rejection at this class's working point, if it has one
        if class_name in rejection_targets:
            target = rejection_targets[class_name]
            entry["rej_part_wp"] = rejections.get(target, np.nan)
            entry["rej_part_wp_tpr"] = target

        per_class[class_name] = entry

    metrics["per_class"] = per_class
    return metrics


def regression_metrics(predictions, targets):
    """
    MAE and RMSE, in the units of the targets.

    :param predictions: predicted values (n,) or (n, 1)
    :param targets: true values (n,)
    :return: dict with task, mae, rmse, n
    """
    # make both 1-D arrays of length n
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)
    errors = predictions - targets
    return {"task": "regression", "mae": float(np.abs(errors).mean()),
            "rmse": float(np.sqrt((errors ** 2).mean())), "n": int(len(targets))}


def score_of(metrics):
    """
    One number per run, higher is better. Accuracy for classification, minus the MAE for regression.

    :param metrics: dict from compute_metrics or regression_metrics
    :return: float
    """
    if metrics.get("task") == "regression":
        return -metrics["mae"]
    return metrics["accuracy"]


def selection_score(metrics, metric=None):
    """
    The validation number used to pick the best checkpoint, higher is better.

    By default this is score_of. A config can name another key with
    training.select_metric, e.g. auroc_macro on JetSet. Error keys (mae, rmse) get a minus sign.

    :param metrics: dict from compute_metrics or regression_metrics
    :param metric: key of the metrics dict, or None for score_of
    :return: float
    """
    if not metric:
        return score_of(metrics)
    value = float(metrics[metric])
    if metric in ("mae", "rmse"):
        return -value
    return value


def seed_bootstrap_ci(values, n_boot=10000, level=0.95, seed=0):
    """
    Mean over seeds with a bootstrap confidence interval.

    n_boot times, we pick len(values) values at random (repeats allowed) and take
    their mean. The middle `level` share of those means is the interval.

    :param values: one value per seed. nan values are removed
    :param n_boot: number of resamples
    :param level: confidence level
    :param seed: random seed for the resampling
    :return: (mean, lower bound, upper bound)
    """
    values = np.asarray(values, dtype=np.float64)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return (np.nan, np.nan, np.nan)

    # one resample per row
    rng = np.random.default_rng(seed)
    resamples = rng.choice(values, size=(n_boot, len(values)), replace=True)
    resample_means = resamples.mean(1)

    # for level=0.95, cut 2.5% from each end
    tail = (1 - level) / 2
    lower = np.quantile(resample_means, tail)
    upper = np.quantile(resample_means, 1 - tail)
    return float(values.mean()), float(lower), float(upper)


def format_table(metrics, class_names=CLASS_NAMES, background=None):
    """
    Small text table of the output of compute_metrics or regression_metrics.

    :param metrics: dict from compute_metrics or regression_metrics
    :param class_names: class names, in label order
    :param background: background class name (default: the first class)
    :return: multi-line string
    """
    # regression is one line
    if metrics.get("task") == "regression":
        return f"MAE {metrics['mae']:.5g}   RMSE {metrics['rmse']:.5g}   n={metrics['n']}"

    if background is None:
        background = class_names[0]

    # format codes: :6s pads text to 6 characters, :>10s puts text on the right of 10 characters,
    # :7.4f is a number 7 characters wide with 4 digits after the point
    lines = [
        f"accuracy {metrics['accuracy']:.4f}   macro AUROC {metrics['auroc_macro']:.4f}   n={metrics['n']}",
        f"{'class':6s} {'acc':>7s} {'Rej50':>10s} {'Rej70':>10s} {'Rej99':>10s} {'Rej99.5':>10s}",
    ]

    for class_name in class_names:
        entry = metrics["per_class"][class_name]
        # the background class has no rejections, so its row is only the accuracy
        if class_name == background:
            lines.append(f"{class_name:6s} {entry['accuracy']:7.4f}")
            continue
        rej_50 = entry.get("rej_at_50", np.nan)
        rej_70 = entry.get("rej_at_70", np.nan)
        rej_99 = entry.get("rej_at_99", np.nan)
        rej_99_5 = entry.get("rej_at_99.5", np.nan)
        lines.append(f"{class_name:6s} {entry['accuracy']:7.4f} {rej_50:10.1f} {rej_70:10.1f} {rej_99:10.1f} {rej_99_5:10.1f}")
    return "\n".join(lines)