import os
import sys

# add the project folder to the import path so `import geocouple` works
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import torch

from geocouple.analysis.couplings import bootstrap_spearman, coupling_vs_zero_ablation, rescaling_check, seed_stability
from geocouple.analysis.zero_ablation import input_rms, run_zero_ablations
from geocouple.config import experiment_name_from_command_line, load_experiment, run_settings
from geocouple.models.coupled_part import build_model
from geocouple.models.coupling import coupling_values
from geocouple.training.checkpoint import best_path, load_checkpoint
from geocouple.data.datasets import dataset_of_config, num_classes
from geocouple.analysis.loaders import evaluation_loader
from geocouple.training.train import fill_target_scale, target_scale, task_of


def row_for_json(row):
    """
    Copy of one row with numpy arrays turned into lists, so json can save it.

    :param row: one row (dict) from run_zero_ablations
    :return: new dict
    """
    converted = {}
    for field, value in row.items():
        if isinstance(value, np.ndarray):
            converted[field] = value.tolist()
        else:
            converted[field] = value
    return converted


def rounded_lists(arrays, decimals):
    """
    Round every array in a dict and turn it into a list, for printing.

    :param arrays: dict of numpy arrays
    :param decimals: digits to keep after the decimal point
    :return: dict of rounded lists
    """
    rounded = {}
    for name, values in arrays.items():
        rounded[name] = np.round(values, decimals).tolist()
    return rounded


def main():
    """
    Run the zero ablation tests for every seed and save zero_ablation_summary.json.
    """
    config = load_experiment(experiment_name_from_command_line())
    run = run_settings(config)
    run_dir = run["out"]
    seeds = run["seeds"]
    split = config["zero_ablation"]["split"]
    max_jets = config["zero_ablation"]["max_jets"]
    # scale factors for the rescaling test, () if not set
    scales = tuple(config["zero_ablation"].get("scales") or ())

    # use the gpu if there is one and no device was given
    device = run["device"]
    if not device:
        if torch.cuda.is_available():
            device = "cuda:0"
        else:
            device = "cpu"

    print(f"experiment {config['experiment_name']}  run_dir {run_dir}  seeds {seeds}  split {split}")

    fill_target_scale(config, config["data"]["train"])
    # "classification" or "regression"
    task = task_of(config)

    # regression needs the target's (mean, std). it is the same for every seed
    scale = None
    if task == "regression":
        scale = target_scale(config)

    # not shuffled, so every seed sees the same jets in the same order
    # with max_jets set, each file (one class) gives the same number of jets
    loader = evaluation_loader(config["data"][split], config, max_jets)

    # a smaller loader for input_rms, with jets from every file so every class counts the same
    rms_jets = int(config["zero_ablation"].get("rms_jets", 20000))
    rms_loader = evaluation_loader(config["data"][split], config, rms_jets)

    # coupling values of each seed, compared at the end
    couplings_per_seed = []
    summary = {}

    for seed in seeds:
        # e.g. "seed0"
        key = f"seed{seed}"

        # a seed is finished only when train.py has written its result file
        if not os.path.exists(os.path.join(run_dir, f"{key}_result.json")):
            print(f"\n== {key}: no {key}_result.json in {run_dir} (seed not finished), skipped")
            continue

        # build a new model and load the best saved weights
        model = build_model(config).to(device)
        load_checkpoint(best_path(run_dir, key), model=model, map_location=device, restore_rng=False)
        print(f"\n{key} couplings: {rounded_lists(coupling_values(model), 3)}")

        # turn couplings off or scale them, and record how the score changes (also saved to the .npz)
        npz_path = os.path.join(run_dir, f"{key}_zero_ablations.npz")
        rows = run_zero_ablations(
            model,
            loader,
            device,
            max_jets,
            num_classes=num_classes(dataset_of_config(config)),
            out_path=npz_path,
            task=task,
            target_scale=scale,
            scales=scales,
        )

        # test 1: do bigger couplings cost more when set to 0
        # rms is the typical size of each coupling's input, so |c| x rms is the coupling's real effect
        rms = input_rms(model, rms_loader, device, n_batches=10 ** 9)

        # spearman's rho near 1 means bigger coupling, bigger cost
        rho, p_value, n_points, norms, costs = coupling_vs_zero_ablation(rows, scale=rms)
        # the same test with the change in outputs (kl) as the cost, only reported
        rho_kl, unused_p, unused_n, unused_norms, unused_costs = coupling_vs_zero_ablation(rows, scale=rms, cost="kl")

        # 95% interval for rho by resampling the points
        lower, upper = bootstrap_spearman(norms, costs)
        print(f"[{key}] Spearman(|coupling|, zero ablation cost) over {n_points} heads: rho={rho:.3f} (95% CI {lower:.3f}..{upper:.3f}) p={p_value:.3g}")
        print(f"[{key}] Spearman(|coupling|, output shift KL) over the same heads: rho_kl={rho_kl:.3f}")

        # test 2: scale each coupling by different amounts and check the cost grows step by step
        graded = rescaling_check(rows)
        # all encodings together
        pooled = graded["pooled"]
        print(f"[{key}] graded test: Spearman(coupling change, cost) over {pooled['n']} scaled rows: "
              f"rho={pooled['rho']:.3f} p={pooled['p']:.3g}")

        for name, entry in graded["per_encoding"].items():
            print(f" {name:<20s} scales={np.round(entry['scales'], 2).tolist()} scores={np.round(entry['scores'], 4).tolist()} rho={entry['rho']:.3f}")

        json_rows = []
        for row in rows:
            json_rows.append(row_for_json(row))

        # how many edges the same-degree shuffle can move, read back from the .npz
        # empty for a model without curvature. tri_* is the shuffle that also keeps the triangle count
        same_degree = {}
        count_names = ("edges", "movable", "frc_changeable", "orc_changeable", "tri_movable", "tri_frc_changeable", "tri_orc_changeable")
        with np.load(npz_path) as saved:
            for name in count_names:
                if "same_degree_" + name in saved:
                    same_degree[name] = int(saved["same_degree_" + name])

        summary[key] = {
            "rho": rho,
            "p": p_value,
            "n": n_points,
            "ci": [lower, upper],
            "rho_kl": rho_kl,
            "input_rms": rms,
            "input_rms_jets": rms_jets,
            "rows": json_rows,
            "graded": graded,
            "same_degree": same_degree,
        }

        couplings_per_seed.append(coupling_values(model))

    # for each coupling, the fraction of seeds with the same sign
    if len(couplings_per_seed) > 1:
        agreement = seed_stability(couplings_per_seed)
        print(f"\nsign agreement across seeds: {rounded_lists(agreement, 2)}")
        summary["sign_agreement"] = {}
        for name, values in agreement.items():
            summary["sign_agreement"][name] = values.tolist()

    # default=float saves numpy numbers as plain floats
    with open(os.path.join(run_dir, "zero_ablation_summary.json"), "w") as summary_file:
        json.dump(summary, summary_file, indent=1, default=float)


if __name__ == "__main__":
    main()