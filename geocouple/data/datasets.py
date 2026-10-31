DATASETS = {
    "jetclass": {
        "task": "classification",
        "class_names": ["QCD", "Hbb", "Hcc", "Hgg", "H4q", "Hqql", "Zqq", "Wqq", "Tbqq", "Tbl"],
        "background": "QCD",
        "rejection_targets": {"Hbb": 0.5, "Hcc": 0.5, "Hgg": 0.5, "H4q": 0.5, "Hqql": 0.99,
                              "Zqq": 0.5, "Wqq": 0.5, "Tbqq": 0.5, "Tbl": 0.995},
        "num_features": 17,
        "max_particles": 128,
        "coordinates": "etaphi",
    },
    "jetnet": {
        "task": "classification",
        "class_names": ["g", "q", "t", "w", "z"],
        "background": "g",
        "rejection_targets": {"q": 0.5, "t": 0.5, "w": 0.5, "z": 0.5},
        "num_features": 7,
        "max_particles": 30,
        "coordinates": "etaphi",
    },
    "jetset": {
        "task": "classification",
        "class_names": ["light", "c", "b", "tau"],
        "background": "light",
        "rejection_targets": {"c": 0.5, "b": 0.7, "tau": 0.5},
        "num_features": 10,
        "max_particles": 40,          # replaced later by the number of track slots in the prepared file
        "coordinates": "etaphi",
    },
    "qm9": {
        "task": "regression",
        "targets": ["A", "B", "C", "mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "U0", "U", "H", "G", "Cv"],
        "default_target": "gap",
        "num_features": 8,            # 3 for the position (x, y, z, centered) + 5 for the atom type (H, C, N, O or F)
        "max_particles": 29,
        "coordinates": "xyz",
    },
}


#Background rejection is reported against ``background`` at the working points
# in ``rejection_targets`` (ParT's Table 3 for JetClass). JetNet uses 50% signal
# efficiency against gluon jets for every class. JetSet uses the ATLAS 70%
# b tagging working point for b jets and 50% for c and tau jets, all against light jets.

def dataset_info(name):
    """
    Look up one dataset in the DATASETS table

    :param name: dataset name (for example "jetnet")
    :return: the dict with that dataset's settings
    """
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; have: {', '.join(DATASETS)}")
    return DATASETS[name]


def dataset_of_config(config):
    """
    Find out which dataset a config uses

    name is stored at config["data"]["dataset"] so if config does not say we assume "jetclass"

    :param config: config dict
    :return: dataset name
    """
    # .get(key, default) returns the default when key is missing
    # so this works even if the config has no "data" part at all
    data_part = config.get("data", {})
    return data_part.get("dataset", "jetclass")



def num_classes(name):
    """
    How many numbers model must output for this dataset

    For classification it is the number of classes
    For regression it is 1, because the model predicts a single number

    :param name: dataset name
    :return: int
    """
    info = dataset_info(name)
    if info["task"] == "regression":
        return 1
    return len(info["class_names"])


def check_model_matches_dataset(config):
    """
    Make sure the model sizes in a config fit its dataset.

    If they do not fit, this raises a ValueError so the mistake is caught
    before training starts. If everything is fine, nothing happens.

    :param config: experiment config
    """
    name = dataset_of_config(config)
    info = dataset_info(name)
    model = config["model"]

    # Check 1: the model must expect the same number of features per particle as the dataset has
    # (17 is used if the config does not say)
    model_features = int(model.get("num_features", 17))
    if model_features != info["num_features"]:
        raise ValueError(f"model.num_features is {model.get('num_features')}, dataset {name} has {info['num_features']}")

    # Check 2: the model must output the right number of values
    # (10 is used if the config does not say.)
    model_classes = int(model.get("num_classes", 10))
    if model_classes != num_classes(name):
        raise ValueError(f"model.num_classes is {model.get('num_classes')}, dataset {name} needs {num_classes(name)}")
