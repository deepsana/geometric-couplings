from .. import paths
from ..training.train import make_loader


def evaluation_loader(split_name, config, max_jets=None):
    """
    A loader for analysis runs. It does not shuffle, and a cap on jets is split evenly across files.

    Each test file of JetClass and JetNet has only one class, and files are read in name order.
    So the first N jets of a split would all be one class.
    Taking max_jets // n_files jets from every file gives every class the same share.

    :param split_name: name of the split in the data section of the config
    :param config: the experiment config
    :param max_jets: most jets to use, or None for the whole split
    :return: DataLoader
    """
    model = config["model"]

    # the graph settings (radius, graph type, k, kt) pick which cache files to read
    files = paths.cache_files(
        split_name,
        model["radius"],
        model.get("graph_type", "radius"),
        model.get("knn_k"),
        model.get("kt"),
    )

    # jets per file. None means no cap
    per_file = None
    if max_jets is not None:
        # at least 1 jet per file
        per_file = max(1, int(max_jets) // len(files))

    # False means do not shuffle
    return make_loader(split_name, config, False, max_jets_per_file=per_file)