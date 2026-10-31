import h5py
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from .. import paths
from .sources import read_source

ARRAY_KEYS = ("features", "vectors", "points", "mask")  # per-jet arrays we take from the source file
OPTIONAL_KEYS = ("origin", "bond")  # Extra per-jet arrays some sources have


class JetDataset(IterableDataset):
    """
    Hands out jets one at a time, read from a list of curvature files and
    the source files they point to.

    :param curvature_paths: list of .h5 files written by ``build_curvature_file``
    :param radius: graph radius the model expects; every file must have the same one
    :param shuffle: True for training (mix the files and shuffle the jets),
        False for evaluation (keep the jets in order)
    :param max_jets_per_file: use at most this many jets from each file
        (None means use all of them)
    :param block_size: how many rows to read from one file at a time
    :param seed: number that controls the shuffling (same seed = same shuffle)
    :param target: name of the value to predict for QM9 sources (the others ignore it)
    :param graph_type: kind of graph the model expects, "radius", "knn", "complete" or "kt";
        every file must hold that kind
    :param k: number of neighbors the model expects for a kNN graph
    :param kt: kT-threshold settings the model expects for a kt graph
    :param fraction: use only this share of each file's jets (for example 0.1
        for 10%). It is applied after ``max_jets_per_file``. It is used to
        test how the results change with less training data. None uses all.
    """

    def __init__(self, curvature_paths, radius, shuffle, max_jets_per_file=None, block_size=2000, seed=0, target=None,
                 graph_type="radius", k=None, fraction=None, kt=None):
        if not curvature_paths:
            raise ValueError("no curvature files")
        if fraction is not None and not 0 < fraction <= 1:
            raise ValueError(f"fraction must be in (0, 1], got {fraction}")

        # One small dict per file. It remembers where the curvature file is,
        # where its source file is, and how many jets we will use from it.
        self.files = []

        # This stays True only if every file has ORC values.
        self.has_orc = True

        for path in curvature_paths:
            with h5py.File(path, "r") as h5_file:
                # Check 1: the file must hold the kind of graph the model uses.
                # (Files written before graph_type existed are radius graphs.)
                file_graph = str(h5_file.attrs.get("graph_type", "radius"))
                if file_graph != graph_type:
                    raise ValueError(f"{path} holds a {file_graph} graph, the model uses {graph_type}")

                # Check 2: the graph must have been built with the same setting
                # the model uses (k for a kNN graph, the radius for a radius graph).
                if graph_type == "knn":
                    file_k = int(h5_file.attrs.get("k", 0))
                    if k is None or file_k != int(k):
                        raise ValueError(f"{path} was built with k={file_k}, the model uses k={k}")
                elif graph_type == "complete":
                    pass  # the complete graph has no setting
                elif graph_type == "kt":
                    from ..geometry.numpy_ref import kt_settings
                    wanted = kt_settings(kt)
                    for name, value in wanted.items():
                        file_value = h5_file.attrs.get(f"kt_{name}")
                        if file_value is None or not np.isclose(float(file_value), float(value)):
                            raise ValueError(f"{path} was built with kt {name}={file_value}, the model uses {value}")
                else:
                    file_radius = float(h5_file.attrs["radius"])
                    if not np.isclose(file_radius, radius):
                        raise ValueError(f"{path} was built with radius {file_radius}, the model uses {radius}")

                n_jets = len(h5_file["entries"])  # count jets
                if max_jets_per_file is not None:
                    n_jets = min(n_jets, max_jets_per_file)  # dont go above this
                if fraction is not None:
                    n_jets = max(1, int(round(n_jets * fraction)))  # keep only a share of them --but at leeast 1

                # If even one file has no orc we do not use ors at all
                if not h5_file.attrs["has_orc"]:
                    self.has_orc = False

                # curvature file stores path of the source file it was made from
                source = paths.source_from_cache(h5_file.attrs["source"])
                self.files.append({"path": path, "source": source, "n_jets": n_jets})

        self.shuffle = shuffle
        self.block_size = block_size
        self.seed = seed
        self.target = target

        self.epoch = 0

    def __len__(self):
        total = 0
        for file_info in self.files:
            total += file_info["n_jets"]
        return total

    def make_chunks(self, rng):
        """
        Split rows of every file into chunks for one pass over data.

        A chunk is a list of pieces. Each piece is (file index, first row, end row)
        and means "read these rows from this file".
        The end row is not included, just like in ``range``

        :param rng: numpy random generator, used only when shuffling
        :return: list of chunks; a chunk is a list of (file index, first row, end row)
        """
        chunks = []

        if self.shuffle:

            # find biggest file so we know how far rows go
            largest_file = 0
            for file_info in self.files:
                largest_file = max(largest_file, file_info["n_jets"])

            for start in range(0, largest_file, self.block_size):
                chunk = []
                for file_index, file_info in enumerate(self.files):
                    # Do not read past the end of this file.
                    stop = min(start + self.block_size, file_info["n_jets"])
                    # A smaller file may have no rows left. Then it is skipped.
                    if start < stop:
                        chunk.append((file_index, start, stop))
                chunks.append(chunk)

            # put chunks in a random order
            rng.shuffle(chunks)
        else:
            # Evaluation: go through the files in order.
            # One chunk = one block of rows from one file
            for file_index, file_info in enumerate(self.files):
                for start in range(0, file_info["n_jets"], self.block_size):
                    stop = min(start + self.block_size, file_info["n_jets"])
                    chunks.append([(file_index, start, stop)])

        return chunks

    def read_rows(self, file_index, start, stop):
        """
        Read some rows of one curvature file and the matching jets of its source file

        :param file_index: position of the file in ``self.files``
        :param start: first row
        :param stop: row after the last one
        :return: list of item dicts, one per jet
        """
        file_info = self.files[file_index]

        #  read the graph and the curvatures from the curvature file
        with h5py.File(file_info["path"], "r") as h5_file:
            # "entries" says which jets of the source file these rows belong to.
            entries = h5_file["entries"][start:stop]

            # The edges of ALL jets are saved in one long array, one jet after
            # another. "edge_offsets" says where each jet's edges begin in
            # that long array: the edges of jet number `row` are at positions
            # edge_offsets[row] up to (not including) edge_offsets[row + 1].
            # We read one extra offset (stop + 1) so we know where the last jet ends.
            edge_offsets = h5_file["edge_offsets"][start:stop + 1]
            first_edge = edge_offsets[0]
            last_edge = edge_offsets[-1]

            # Read only the part of long arrays that our jets need
            # An edge joins particle edge_src[k] and particle edge_dst[k].
            edge_src = h5_file["edge_src"][first_edge:last_edge].astype(np.int64)
            edge_dst = h5_file["edge_dst"][first_edge:last_edge].astype(np.int64)
            frc = h5_file["frc"][first_edge:last_edge].astype(np.float32)
            orc = None
            if self.has_orc:
                orc = h5_file["orc"][first_edge:last_edge].astype(np.float32)

        # build model features for  same jets from source file
        jets = read_source(file_info["source"], entries, target=self.target)

        # make one dict per jet
        items = []
        for row in range(len(entries)):
            # where this jet's edges are inside the part we read. We subtract
            # first_edge because our part starts there, not at 0.
            edge_start = edge_offsets[row] - first_edge
            edge_stop = edge_offsets[row + 1] - first_edge

            item = {"label": jets["label"][row]}
            for key in ARRAY_KEYS:
                item[key] = jets[key][row]
            for key in OPTIONAL_KEYS:
                if key in jets:
                    item[key] = jets[key][row]
            item["edge_src"] = edge_src[edge_start:edge_stop]
            item["edge_dst"] = edge_dst[edge_start:edge_stop]
            item["frc"] = frc[edge_start:edge_stop]
            if orc is not None:
                item["orc"] = orc[edge_start:edge_stop]
            items.append(item)
        return items

    def __iter__(self):
        # PyTorch can run several copies of this dataset at the same time
        # ("workers") to load data faster. Find out which worker we are.
        # With no workers, we act like worker 0 out of 1.
        worker = get_worker_info()
        worker_id = 0
        num_workers = 1
        if worker is not None:
            worker_id = worker.id
            num_workers = worker.num_workers

        # The random generator for this pass. It is made from the seed and
        # the pass number, so each pass is shuffled differently, but a run
        # with the same seed always gives the same shuffles.
        rng = np.random.default_rng([self.seed, self.epoch])
        self.epoch += 1

        chunks = self.make_chunks(rng)
        for chunk_index in range(worker_id, len(chunks), num_workers):
            # Read all the pieces of this chunk into one list of jets.
            items = []
            for file_index, start, stop in chunks[chunk_index]:
                items.extend(self.read_rows(file_index, start, stop))

            # Decide the order to hand the jets out in. For training it is random.
            order = np.arange(len(items))
            if self.shuffle:
                rng.shuffle(order)

            # Hand the jets out one at a time.
            for item_index in order:
                yield items[item_index]


def stack_items(items, key, n_particles):
    """
    Take one array from every item cut it to the first `n_particles` particles and stack results into one tensor

    :param items: list of item dicts
    :param key: which array to stack
    :param n_particles: number of particles to keep
    :return: torch tensor with a new batch axis in front
    """
    trimmed = []
    for item in items:
        if key in ("features", "vectors"):
            trimmed.append(item[key][:, :n_particles])  # Shape (channels, particles)
        elif key == "bond":
            trimmed.append(item[key][:n_particles, :n_particles])  # Shape (particles, particles)
        else:
            trimmed.append(item[key][:n_particles])

    return torch.from_numpy(np.stack(trimmed))


def collate(items):
    """
    Combine a list of items into one batch, cut down to the longest jet in it.

    Each jet's list of edges is turned into (B, P, P) tables, where B is the
    number of jets in the batch and P is the number of particles. Position
    [b, i, j] is about the edge between particles i and j of jet b:

    - "adjacency" (bool): True if there is an edge
    - "frc_edge": the FRC value of the edge (0 where there is no edge)
    - "orc_edge": the ORC value of the edge (0 where there is no edge);
      only added if the files have ORC

    "label" is a long (whole number) tensor for classification and a float
    tensor for regression. "origin" (B, P) and "bond" (B, P, P) are added
    when the items have them.

    :param items: list of item dicts from ``JetDataset``
    :return: dict of tensors
    """
    batch_size = len(items)

    # find the longest jet in the batch and collect labels.
    # mask marks the real particles, so adding it up gives the number of particles in a jet.
    longest_jet = 1
    labels = []
    for item in items:
        longest_jet = max(longest_jet, int(item["mask"].sum()))
        labels.append(item["label"])

    # stack per-jet arrays cut to the longest jet
    batch = {}
    for key in ARRAY_KEYS:
        batch[key] = stack_items(items, key, longest_jet)
    for key in OPTIONAL_KEYS:
        if key in items[0]:
            batch[key] = stack_items(items, key, longest_jet)

    # labels
    labels = np.asarray(labels)
    if np.issubdtype(labels.dtype, np.integer):
        batch["label"] = torch.as_tensor(labels, dtype=torch.long)
    else:
        batch["label"] = torch.as_tensor(labels, dtype=torch.float32)

    # start with empty tables (all False / all zeros) and fill in edges
    has_orc = "orc" in items[0]
    adjacency = torch.zeros(batch_size, longest_jet, longest_jet, dtype=torch.bool)
    frc_edge = torch.zeros(batch_size, longest_jet, longest_jet, dtype=torch.float32)
    orc_edge = torch.zeros(batch_size, longest_jet, longest_jet, dtype=torch.float32)
    for i in range(batch_size):
        # Edge number k of this jet joins particle src[k] and particle dst[k]
        src = items[i]["edge_src"]
        dst = items[i]["edge_dst"]

        # Each edge is written twice, at [src, dst] and at [dst, src], so it
        # can be looked up from either of its two particles
        adjacency[i, src, dst] = True
        adjacency[i, dst, src] = True
        frc_values = torch.from_numpy(items[i]["frc"])
        frc_edge[i, src, dst] = frc_values
        frc_edge[i, dst, src] = frc_values
        if has_orc:
            orc_values = torch.from_numpy(items[i]["orc"])
            orc_edge[i, src, dst] = orc_values
            orc_edge[i, dst, src] = orc_values

    batch["adjacency"] = adjacency
    batch["frc_edge"] = frc_edge
    if has_orc:
        batch["orc_edge"] = orc_edge
    return batch


def to_device(batch, device):
    """
    Move every tensor in a batch to ``device`` (for example the GPU).

    :param batch: dict from ``collate``
    :param device: torch device
    :return: new dict with the tensors on ``device``; other values are unchanged
    """
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    return moved
