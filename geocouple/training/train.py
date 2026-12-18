import os
import numpy as np
import json
import math
import random
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import h5py

from .. import paths
from ..data import sources
from ..data.dataset import JetDataset, collate, to_device
from ..data.datasets import check_model_matches_dataset, dataset_info, dataset_of_config
from ..eval.metrics import compute_metrics, format_table, regression_metrics, score_of, selection_score
from ..models.coupled_part import build_model
from ..models.coupling import coupling_values
from .checkpoint import best_path, load_checkpoint, maybe_resume, save_checkpoint
from .tracker import log_couplings, new_tracker, plot_tracker, save_tracker


def set_seed(seed):
    """
    Set the seed of every random number generator we use (python, numpy, torch).

    With the same seed the random choices are the same every run.

    :param seed: integer seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(split_name, config, shuffle, max_jets_per_file=None, seed=0):
    """
    Build a DataLoader that hands out one split batch by batch.

    :param split_name: split name from the config's data section
    :param config: experiment config
    :param shuffle: True for training (mix the order and drop the last batch if it is not full)
    :param max_jets_per_file: read at most this many jets from each file, or None for all
    :param seed: seed for the shuffling
    :return: DataLoader that gives ready-made batches
    """
    # these settings say how the graph of each jet was built
    radius = config["model"]["radius"]
    graph_type = config["model"].get("graph_type", "radius")
    k = config["model"].get("knn_k")
    kt = config["model"].get("kt")

    # only training may use a fraction of the data
    fraction = None
    if shuffle:
        fraction = config["data"].get("train_fraction")

    files = paths.cache_files(split_name, radius, graph_type, k, kt)
    block_size = config["data"].get("block_size", 2000)
    target = config["data"].get("target")
    dataset = JetDataset(files, radius, shuffle, max_jets_per_file, block_size=block_size, seed=seed, target=target, graph_type=graph_type, k=k, fraction=fraction, kt=kt)

    # num_workers is how many helper processes load data in the background
    num_workers = config["training"].get("num_workers", 4)
    batch_size = config["training"]["batch_size"]
    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate, num_workers=num_workers, pin_memory=True, drop_last=shuffle, persistent_workers=num_workers > 0)


def warmup_cosine(step, total, warmup, floor=0.02):
    """
    The number to multiply the base learning rate by at a given step.

    During warmup it grows in a straight line up to 1. After that it slides
    down along a cosine curve from 1 to floor.

    :param step: current step
    :param total: total number of steps
    :param warmup: number of warmup steps
    :param floor: the multiplier at the very end
    :return: multiplier
    """
    if step < warmup:
        return (step + 1) / warmup

    # progress goes from 0 (warmup just ended) to 1 (training is over)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(progress, 1.0)

    # 0.5 * (1 + cos(pi * progress)) goes smoothly from 1 down to 0
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def forward_batch(model, batch, device):
    """
    Run the model on one batch.

    :param model: model to run
    :param batch: batch dict from the DataLoader
    :param device: device (CPU or GPU) to move the batch to
    :return: (outputs, regularization loss, labels); outputs are class scores (B, C) or regression values (B, 1)
    """
    batch = to_device(batch, device)
    outputs, aux = model(batch["features"], batch["vectors"], batch["points"], batch["mask"],
                         adjacency=batch["adjacency"], frc_edge=batch["frc_edge"],
                         orc_edge=batch.get("orc_edge"), return_aux=True)
    # aux holds extra things the model returns, we only need the regularization loss
    return outputs, aux["reg_loss"], batch["label"]


def task_of(config):
    """
    Say whether the config's dataset is "classification" or "regression".

    :param config: experiment config
    :return: task name
    """
    dataset_name = dataset_of_config(config)
    return dataset_info(dataset_name)["task"]


def target_scale(config):
    """
    The mean and std used to standardize the regression target.

    Classification configs do not have them, so the mean is 0 and the std is 1.

    :param config: experiment config
    :return: (mean, std)
    """
    data = config["data"]
    mean = float(data.get("target_mean", 0.0))
    std = float(data.get("target_std", 1.0))
    return mean, std


def loss_of(outputs, labels, config, label_smoothing=0.0):
    """
    The training loss on one batch.

    Classification uses cross-entropy. Regression uses the mean squared
    error on the standardized target.

    :param outputs: model outputs (B, C) or (B, 1)
    :param labels: class numbers (B,) or target values (B,)
    :param config: experiment config
    :param label_smoothing: label smoothing for the cross-entropy
    :return: the loss as a one-number tensor
    """
    if task_of(config) == "regression":
        mean, std = target_scale(config)
        # standardize the true values the same way the model was trained to predict them
        standardized = (labels.float() - mean) / std
        # squeeze(-1) turns (B, 1) into (B,) so it matches the labels
        return F.mse_loss(outputs.float().squeeze(-1), standardized)
    return F.cross_entropy(outputs.float(), labels, label_smoothing=label_smoothing)


def outputs_in_units(outputs, config):
    """
    Turn raw model outputs into values we can compare with the labels.

    Classification outputs are returned as they are. Regression outputs are
    un-standardized so they are in the target's real units.

    :param outputs: numpy array of model outputs
    :param config: experiment config
    :return: numpy array; regression values have shape (n,)
    """
    if task_of(config) == "regression":
        mean, std = target_scale(config)
        # standardizing was (value - mean) / std, so the reverse is value * std + mean
        return outputs.reshape(-1) * std + mean
    return outputs


def metrics_of(outputs, labels, config):
    """
    Scores of a set of predictions, for the config's dataset.

    :param outputs: class scores (n, C), or regression values (n,) in the target's units
    :param labels: true classes or true target values
    :param config: experiment config
    :return: dict from compute_metrics or regression_metrics
    """
    info = dataset_info(dataset_of_config(config))
    if info["task"] == "regression":
        return regression_metrics(outputs, labels)
    return compute_metrics(outputs, labels, info["class_names"], info["background"], info["rejection_targets"])


def batch_correct(outputs, labels, config):
    """
    Count how many predictions in a batch are correct. Regression returns 0.

    :param outputs: model outputs
    :param labels: labels
    :param config: experiment config
    :return: int
    """
    if task_of(config) == "regression":
        return 0
    # the predicted class is the one with the highest score
    predicted = outputs.argmax(-1)
    return (predicted == labels).sum().item()


def fill_target_scale(config, split_name):
    """
    For regression, work out the target's mean and std and store them in config["data"].

    The curvature files of the split say which source files they were made
    from. The target column of those source files gives the mean and std.
    Classification configs are not changed.

    :param config: experiment config, changed in place
    :param split_name: training split
    """
    if task_of(config) != "regression" or "target_std" in config["data"]:
        return

    default_target = dataset_info(dataset_of_config(config))["default_target"]
    target = config["data"].get("target", default_target)
    config["data"]["target"] = target

    # every curvature file remembers the source file it was made from
    cache_files = paths.cache_files(split_name, config["model"]["radius"], config["model"].get("graph_type", "radius"), config["model"].get("knn_k"), config["model"].get("kt"))
    source_files = []
    for path in cache_files:
        with h5py.File(path, "r") as h5_file:
            source_files.append(paths.source_from_cache(h5_file.attrs["source"]))

    mean, std = sources.target_stats(source_files, target, config["data"].get("max_jets_per_file"))
    config["data"]["target_mean"] = mean
    config["data"]["target_std"] = std
    print(f"target {target}: mean {mean:.5g} std {std:.5g} (training files)")


@torch.no_grad()
def evaluate(model, loader, device, max_batches=None, config=None):
    """
    Run the model over a whole loader and collect its outputs and the labels.

    The model is not trained here. @torch.no_grad() tells torch not to keep
    what it would need for training, which saves memory.

    :param model: model to evaluate
    :param loader: DataLoader to run over
    :param device: device to run on
    :param max_batches: stop after this many batches, or None for all
    :param config: experiment config; if given, regression outputs come back in the target's units
    :return: (outputs, labels) as numpy arrays
    """
    model.eval()

    all_outputs = []
    all_labels = []
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        outputs, reg_loss, labels = forward_batch(model, batch, device)
        all_outputs.append(outputs.float().cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    # join the per-batch arrays into one big array
    outputs = np.concatenate(all_outputs)
    if config is not None:
        outputs = outputs_in_units(outputs, config)
    return outputs, np.concatenate(all_labels)


def couplings_as_lists(model):
    """
    The model's current coupling values as plain python lists, so json can save them.

    :param model: model with couplings
    :return: dict from coupling name to list of values
    """
    lists = {}
    for name, value in coupling_values(model).items():
        lists[name] = value.tolist()
    return lists


def split_weight_decay(model):
    """
    Sort the model's trainable parameters into two groups: with and without weight decay.

    Weight decay is a small pull that keeps parameters from growing too
    large. Biases and norm layers (parameters with 1 dimension or less), the
    couplings and the class token do not get it.

    :param model: model whose parameters are sorted
    :return: (parameters with weight decay, parameters without weight decay)
    """
    decay = []
    no_decay = []
    for name, parameter in model.named_parameters():
        # skip parameters that are not being trained
        if not parameter.requires_grad:
            continue
        if parameter.ndim <= 1 or "coupling" in name or name.endswith("cls_token"):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return decay, no_decay


def train_one(config, seed, out_dir, device=None):
    """
    Train one model with one seed, then test the best saved copy on the test split.

    Files written into out_dir (S is the seed):
        seed{S}_best.pt           the model from the epoch with the best validation score
        seed{S}_last.pt           the model after the latest epoch
        seed{S}_history.json      the scores of every epoch
        seed{S}_couplings.npz     the coupling values recorded during training
        seed{S}_couplings.png     a plot of those coupling values
        seed{S}_test_logits.npz   the model's outputs and the labels on the test split
        seed{S}_result.json       the final result

    :param config: experiment config from load_experiment
    :param seed: random seed
    :param out_dir: output folder
    :param device: torch device name, or None to use a GPU if there is one
    :return: result dict (seed, best_val_score, best_val_acc, config, n_params, dataset, and the test scores if there is a test split)
    """
    #  setup
    training = config["training"]
    data = config["data"]

    if not device:
        if torch.cuda.is_available():
            device = "cuda:0"
        else:
            device = "cpu"

    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    # the start of every file name, for example "seed0"
    key = f"seed{seed}"

    # stop early if the model sizes do not fit the dataset
    check_model_matches_dataset(config)
    # for regression, work out the target's mean and std
    fill_target_scale(config, data["train"])

    #  data and model
    train_loader = make_loader(data["train"], config, True, data.get("max_jets_per_file"), seed=seed)
    val_loader = make_loader(data["val"], config, False, data.get("max_val_jets_per_file"))
    model = build_model(config).to(device)
    # no reseed after the model is built: the first JetClass run was trained without one and every
    # later run follows the same rule, so the backbone init and the data order are shared across
    # the configurations of a seed (the dropout masks are not, since the encodings draw random
    # numbers when they are built)

    n_params = 0
    for parameter in model.parameters():
        n_params += parameter.numel()

    model_config = config["model"]
    print(f"[{key}] {model_config.get('encodings', [])} node={model_config.get('node_source')} edge={model_config.get('edge_source')} params={n_params / 1e6:.2f}M device={device}")

    #  optimizer and learning rate schedule
    decay, no_decay = split_weight_decay(model)
    parameter_groups = [{"params": decay, "weight_decay": training.get("weight_decay", 0.01)},
                        {"params": no_decay, "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(parameter_groups, lr=training["lr"])

    epochs = training["epochs"]
    steps_per_epoch = len(train_loader)
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(training.get("warmup_frac", 0.05) * total_steps)

    # the scheduler calls this at every step to get the learning rate multiplier
    def lr_multiplier(step):
        return warmup_cosine(step, total_steps, warmup_steps)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)

    # AMP is used only when the config asks for it and we are on a GPU
    use_amp = bool(training.get("amp", False)) and device.startswith("cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # the tracker records the coupling values every log_every steps
    tracker = new_tracker()
    log_every = training.get("log_couplings_every", 100)
    label_smoothing = training.get("label_smoothing", 0.0)
    max_steps_per_epoch = training.get("max_steps_per_epoch")

    #  starting values, or pick up a run that was stopped
    start_epoch = 0
    # best validation score so far, higher is better
    # it is the accuracy for classification and minus the MAE for regression
    best_val_score = -float("inf")
    epochs_without_improvement = 0
    # step counts updates over the whole run, not per epoch
    step = 0

    resume_state = maybe_resume(out_dir, key, model, optimizer, scheduler, map_location=device, enabled=training.get("resume", False))
    if resume_state:
        start_epoch = resume_state["start_epoch"]
        if resume_state["best_metric"] is not None:
            best_val_score = resume_state["best_metric"]
        epochs_without_improvement = resume_state["no_improve"]
        step = resume_state["global_step"]
        print(f"[{key}] resumed at epoch {start_epoch}")

    #  the training loop, one round per epoch
    history = []
    for epoch in range(start_epoch, epochs):
        model.train()
        start_time = time.time()

        # running totals for this epoch
        loss_sum = 0.0   # total loss
        ce_sum = 0.0     # main loss (cross-entropy or MSE)
        reg_sum = 0.0    # regularization loss
        n_correct = 0    # correct predictions
        n_seen = 0       # examples seen

        for batch in train_loader:
            with torch.autocast(device_type="cuda", enabled=use_amp):
                outputs, reg_loss, labels = forward_batch(model, batch, device)
                ce_loss = loss_of(outputs, labels, config, label_smoothing)
                loss = ce_loss + reg_loss.float()

            optimizer.zero_grad(set_to_none=True)      # clear the old gradients
            scaler.scale(loss).backward()              # compute the new gradients
            scaler.unscale_(optimizer)
            # clip the gradients so one update cannot be too large
            torch.nn.utils.clip_grad_norm_(model.parameters(), training.get("grad_clip", 1.0))
            scaler.step(optimizer)                     # change the model's parameters
            scaler.update()
            scheduler.step()                           # move the learning rate along its schedule
            step += 1

            batch_size = labels.numel()
            loss_sum += loss.item() * batch_size
            ce_sum += ce_loss.item() * batch_size
            reg_sum += float(reg_loss) * batch_size
            n_correct += batch_correct(outputs, labels, config)
            n_seen += batch_size

            if step % log_every == 0:
                log_couplings(tracker, model, step, loss.item())

            # optional: cut the epoch short, useful for quick test runs
            if max_steps_per_epoch and step % steps_per_epoch >= max_steps_per_epoch:
                break

        #  check the model on the validation data
        val_outputs, val_labels = evaluate(model, val_loader, device, training.get("max_val_batches"), config)
        # a diverged step can leave NaN or inf in some outputs, and the ROC code then crashes
        # so count those rows, warn, and score the epoch on the finite ones
        finite_rows = np.isfinite(val_outputs.reshape(val_outputs.shape[0], -1)).all(axis=1)
        n_nonfinite = int((~finite_rows).sum())
        if n_nonfinite:
            print(f"[{key}] WARNING: {n_nonfinite} of {len(finite_rows)} validation outputs are not finite in epoch {epoch}; "
                  f"metrics use the finite ones. Run: python scripts/scan_nan.py {config['experiment_name']} --seed {seed} --last")
            val_outputs = val_outputs[finite_rows]
            val_labels = val_labels[finite_rows]
        val_metrics = metrics_of(val_outputs, val_labels, config)
        val_score = selection_score(val_metrics, training.get("select_metric"))

        #  write down the numbers of this epoch
        n_seen = max(n_seen, 1)  # avoids dividing by zero
        record = {"epoch": epoch,
                  "train_loss": loss_sum / n_seen,
                  "train_ce": ce_sum / n_seen,
                  "train_reg": reg_sum / n_seen,
                  "train_acc": n_correct / n_seen,
                  "val_score": val_score,
                  "val_nonfinite": n_nonfinite,
                  "lr": scheduler.get_last_lr()[0],
                  "time_s": time.time() - start_time,
                  "couplings": couplings_as_lists(model)}
        if val_metrics["task"] == "regression":
            record["val_mae"] = val_metrics["mae"]
            record["val_rmse"] = val_metrics["rmse"]
            val_text = f"val_mae {val_metrics['mae']:.5g}"
        else:
            record["val_acc"] = val_metrics["accuracy"]
            record["val_auroc"] = val_metrics["auroc_macro"]
            val_text = f"train_acc {record['train_acc']:.4f} val_acc {record['val_acc']:.4f} val_auc {record['val_auroc']:.4f}"
        history.append(record)

        coupling_summary = ""
        for name, value in coupling_values(model).items():
            coupling_summary += f" {name}={np.abs(value).mean():.3f}"
        print(f"[{key}] ep {epoch:3d} loss {record['train_loss']:.4f} (reg {record['train_reg']:.2e}) {val_text} {record['time_s']:.0f}s couplings{coupling_summary}")

        #  save the best checkpoint when the score improves
        if val_score > best_val_score:
            best_val_score = val_score
            epochs_without_improvement = 0
            save_checkpoint(best_path(out_dir, key), model, optimizer, scheduler, epoch, best_val_score, config, extra={"val_metrics": val_metrics, "global_step": step})
        else:
            epochs_without_improvement += 1

        # always save the "last" checkpoint, the history and the coupling log
        save_checkpoint(os.path.join(out_dir, f"{key}_last.pt"), model, optimizer, scheduler, epoch, best_val_score, config, extra={"no_improve": epochs_without_improvement, "global_step": step})
        with open(os.path.join(out_dir, f"{key}_history.json"), "w") as history_file:
            json.dump(history, history_file, indent=1)
        save_tracker(tracker, os.path.join(out_dir, f"{key}_couplings.npz"))

        # early stopping: give up if the score has not improved for "patience" epochs in a row
        if epochs_without_improvement >= training.get("patience", 1000):
            print(f"[{key}] early stop at epoch {epoch}")
            break

    #  after training
    if tracker["steps"]:
        plot_tracker(tracker, os.path.join(out_dir, f"{key}_couplings.png"))

    info = dataset_info(dataset_of_config(config))
    # which hardware the run used, for the compute appendix (scripts/results.py --compute)
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        gpu_name = torch.cuda.get_device_name(device)
        gpu_count = torch.cuda.device_count()
    else:
        gpu_name = "cpu"
        gpu_count = 0
    result = {"seed": seed, "best_val_score": best_val_score, "best_val_acc": best_val_score, "config": config["config_path"], "n_params": n_params, "dataset": dataset_of_config(config),
              "device": str(device), "gpu_name": gpu_name, "gpu_count": gpu_count, "epochs_run": len(history)}

    # the final test uses the best checkpoint, not the last one
    if data.get("test"):
        load_checkpoint(best_path(out_dir, key), model=model, map_location=device, restore_rng=False)
        test_loader = make_loader(data["test"], config, False, data.get("max_test_jets_per_file"))
        test_logits, test_labels = evaluate(model, test_loader, device, config=config)
        test_metrics = metrics_of(test_logits, test_labels, config)
        print(f"[{key}] TEST\n{format_table(test_metrics, info.get('class_names', []), info.get('background'))}")
        result["test"] = test_metrics
        result["couplings"] = couplings_as_lists(model)
        np.savez(os.path.join(out_dir, f"{key}_test_logits.npz"), logits=test_logits, labels=test_labels)

    with open(os.path.join(out_dir, f"{key}_result.json"), "w") as result_file:
        json.dump(result, result_file, indent=1, default=float)
    return result
