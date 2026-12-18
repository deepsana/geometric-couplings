import numpy as np
import torch

from ..models.coupling import coupling_values


def new_tracker():
    """
    Make an empty log

    :return: tracker dict
    """
    return {"steps": [], "loss": [], "heat_t": [], "couplings": {}}


def find_heat_time(model):
    """
    Find heat kernel time of the model

    We look through all the parts (modules) of the model and use the first one that has a heat kernel.

    :param model: model to search
    :return: heat time as a float, or nan if the model has no heat kernel
    """
    for module in model.modules():
        # A module with a heat kernel has a `kernel` and that kernel has a `t`
        if hasattr(module, "kernel") and hasattr(module.kernel, "t"):
            return float(module.kernel.t)
    return np.nan


@torch.no_grad()
def log_couplings(tracker, model, step, loss):
    """
    Add current coupling values, heat time and loss to the log

    :param tracker: dict from new_tracker
    :param model: the model being trained
    :param step: the training step, counted over the whole run
    :param loss: training loss at this step
    """
    tracker["steps"].append(int(step))
    tracker["loss"].append(float(loss))

    for name, value in coupling_values(model).items():
        if name not in tracker["couplings"]:
            tracker["couplings"][name] = []
        tracker["couplings"][name].append(value)

    tracker["heat_t"].append(find_heat_time(model))


def save_tracker(tracker, path):
    """
    Save log as an .npz file -- file has arrays "steps", "loss" and "heat_t", plus one array called coupling_<name> for each coupling

    :param tracker: dict from new_tracker
    :param path: output .npz path
    """
    arrays = {"steps": np.array(tracker["steps"]),
                  "loss": np.array(tracker["loss"]),
                  "heat_t": np.array(tracker["heat_t"])
                  }
    for name, values in tracker["couplings"].items():
        if values:
            arrays["coupling_" + name] = np.stack(values)
        else:
            arrays["coupling_" + name] = np.zeros((0,))
    np.savez(path, **arrays)


def plot_tracker(tracker, path):
    """
    Plot the log and save the picture.

    The picture has one panel per coupling (with one line per head), and one
    last panel for the heat time. The x-axis of every panel is the step.

    :param tracker: dict from new_tracker
    :param path: output image path
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = tracker["steps"]
    names = list(tracker["couplings"])

    # One panel per coupling plus one for the heat time, stacked top to bottom
    n_panels = len(names) + 1
    fig, axes = plt.subplots(n_panels, 1, figsize=(7, 2.2 * n_panels), sharex=True)
    axes = np.atleast_1d(axes)

    for axis, name in zip(axes, names):
        # Shape (number of logged steps, number of heads)
        values = np.stack(tracker["couplings"][name])
        n_heads = values.shape[1]
        # One line per head. Lines only get a label if there is more than one head.
        for head in range(n_heads):
            label = None
            if n_heads > 1:
                label = f"h{head}"
            axis.plot(steps, values[:, head], lw=1, label=label)

        # A thin black line at 0, so it is easy to see how far each coupling moved from zero.
        axis.axhline(0, color="k", lw=0.5)
        axis.set_ylabel(name)

        # Show a legend only when there are 2 to 8 heads (more would not fit).
        if 1 < n_heads <= 8:
            axis.legend(ncol=4, fontsize=6, frameon=False)

    # Draw last panel: the heat time
    axes[-1].plot(steps, tracker["heat_t"], color="C3")
    axes[-1].set_ylabel("heat t")
    axes[-1].set_xlabel("step")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
