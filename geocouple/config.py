import copy
import os
import sys
import yaml

from . import paths


def merge_dicts(base, override):
    """
    Combine two dicts into a new one. For a key in both, the value from override is used.
    If both values are dicts, they are combined the same way instead of replaced.

    :param base: the dict to start from
    :param override: the dict whose values are used first
    :return: a new dict (base and override do not change)
    """
    merged = copy.deepcopy(base)

    for key in override:
        value = override[key]

        both_are_dicts = False
        if isinstance(value, dict):
            if key in merged and isinstance(merged[key], dict):
                both_are_dicts = True

        if both_are_dicts:
            merged[key] = merge_dicts(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)

    return merged


def load_config(path):
    """
    Read a YAML file into a dict. If it has an "inherit" key, read that file first and put this file on top.

    :param path: path of the YAML file
    :return: config dict, with config_path set to this file
    """
    with open(path) as config_file:
        config = yaml.safe_load(config_file)

    # an empty file gives None
    if not config:
        config = {}

    parent = None
    if "inherit" in config:
        parent = config["inherit"]
        del config["inherit"]

    # the parent path is relative to this file's folder
    if parent is not None:
        this_folder = os.path.dirname(os.path.abspath(path))
        parent_path = os.path.join(this_folder, parent)

        parent_config = load_config(parent_path)
        config = merge_dicts(parent_config, config)

    config["config_path"] = os.path.abspath(path)
    return config


def load_experiment(name, base_path=paths.BASE_CONFIG, experiments_path=paths.EXPERIMENTS_CONFIG):
    """
    The config for one experiment: configs/base.yaml with the experiment's block from
    configs/experiments.yaml on top. A block with ``inherit: <other block>`` gets the other block first.

    :param name: experiment name, a top-level key in experiments.yaml
    :param base_path: path of the shared base config
    :param experiments_path: path of the experiments file
    :return: config dict, with experiment_name and config_path set
    """
    with open(experiments_path) as experiments_file:
        experiments = yaml.safe_load(experiments_file)

    if not experiments:
        experiments = {}

    if name not in experiments:
        known = ", ".join(experiments)
        raise KeyError(f"no experiment '{name}' in {experiments_path}; have: {known}")

    # follow the inherit links: name, its parent, the parent's parent, ...
    chain = []
    current = name
    while current is not None:
        # the same name twice means the inherit links form a loop
        if current in chain:
            raise ValueError(f"inherit cycle at {current}")
        chain.append(current)

        block = experiments[current]
        if not block:
            block = {}
        # None if there is no parent
        current = block.get("inherit")

    # oldest parent first
    chain.reverse()

    config = load_config(base_path)
    for block_name in chain:
        block = experiments[block_name]
        if not block:
            block = {}

        block = dict(block)
        if "inherit" in block:
            del block["inherit"]

        config = merge_dicts(config, block)

    config["experiment_name"] = name
    config["config_path"] = os.path.abspath(experiments_path)
    return config


def experiment_name_from_command_line():
    """
    Read the one argument that train.py and zero_ablation.py take.

    :return: experiment name from configs/experiments.yaml
    """
    # sys.argv looks like ["train.py", "my_experiment"]
    script_name = os.path.basename(sys.argv[0])
    usage = f"usage: {script_name} <experiment>   (names: configs/experiments.yaml)"

    # the script name and exactly one argument
    if len(sys.argv) != 2:
        sys.exit(usage)

    if sys.argv[1] == "-h" or sys.argv[1] == "--help":
        sys.exit(usage)

    return sys.argv[1]


def run_settings(config):
    """
    The run section (seeds, device) with defaults filled in, plus the output folder.

    :param config: experiment config from load_experiment
    :return: dict with seeds, device and out = paths.run_dir(<experiment>)
    """
    run_section = config.get("run")
    if not run_section:
        run_section = {}

    run = dict(run_section)

    # defaults: seed 0, and None lets the script choose the device
    if "seeds" not in run:
        run["seeds"] = [0]
    if "device" not in run:
        run["device"] = None

    run["out"] = paths.run_dir(config["experiment_name"])
    return run