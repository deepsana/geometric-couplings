import os
import random
import numpy as np
import torch


def get_rng_state():
    """
    Collect the rng states of python, numpy, torch and (if there is a GPU) cuda

    :return: dict of RNG states
    """
    state = {"python": random.getstate(),
             "numpy": np.random.get_state(),
             "torch": torch.get_rng_state()
             }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def as_cpu_bytes(value):
    """
    Move a tensor to cpu

    :param value: RNG state, possibly a tensor
    :return: the same state on the CPU
    """
    if isinstance(value, torch.Tensor):
        return value.cpu()
    return value


def restore_rng_state(state):
    """
    Put back the RNG states that get_rng_state saved

    :param state: dict from get_rng_state, or None
    """
    # Nothing to do if no state was saved.
    if not state:
        return

    # put back each one that is in dict
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch") is not None:
        torch.set_rng_state(as_cpu_bytes(state["torch"]))
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        # There is one state per GPU.
        cuda_states = []
        for cuda_state in state["torch_cuda"]:
            cuda_states.append(as_cpu_bytes(cuda_state))
        try:
            torch.cuda.set_rng_state_all(cuda_states)
        except Exception:
            # This can fail if we resume on a machine with a different number
            # of GPUs. Then we skip the cuda RNG instead of crashing.
            pass


def best_path(save_dir, key):
    """
    File path of the best checkpoint for a model key

    :param save_dir: run folder
    :param key: model key, for example seed0
    :return: path of {key}_best.pt
    """
    return os.path.join(save_dir, f"{key}_best.pt")


def last_path(save_dir, key):
    """
    File path of the most recent checkpoint for a model key

    :param save_dir: run folder
    :param key: model key, for example seed0
    :return: path of {key}_last.pt
    """
    return os.path.join(save_dir, f"{key}_last.pt")


def save_checkpoint(path, model, optimizer=None, scheduler=None, epoch=None, best_metric=None, config=None,
                    save_rng=True, extra=None):
    """
    Save a checkpoint to `path`

    :param path: output file
    :param model: model to save
    :param optimizer: optimizer to save, or None
    :param scheduler: learning rate scheduler to save, or None
    :param epoch: the epoch that just finished
    :param best_metric: best validation score so far
    :param config: experiment config dict
    :param save_rng: if True, also save the RNG states
    :param extra: dict of extra things to store next to the others
        (for example no_improve, global_step)
    :return: path
    """
    # put everything we want to save into one dict
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": None,
        "scheduler_state_dict": None,
        "best_metric": best_metric,
        "config": config,
        "rng": None,
    }
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    if save_rng:
        checkpoint["rng"] = get_rng_state()
    if extra:
        checkpoint.update(extra)

    # make sure folder exists -- if the path has no folder part "." means the current folder
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    # write to a temporary file first then rename it to the real  name
    temp_path = path + ".tmp"
    torch.save(checkpoint, temp_path)
    os.replace(temp_path, path)
    return path


def load_checkpoint(path, model=None, optimizer=None, scheduler=None, map_location="cpu", restore_rng=True,
                    strict=True):
    """
    Load a checkpoint and put its saved state into every object that is passed in.

    :param path: checkpoint file
    :param model: model to load the weights into, or None
    :param optimizer: optimizer to restore, or None
    :param scheduler: scheduler to restore, or None
    :param map_location: the device (CPU or GPU) to put the loaded tensors on
    :param restore_rng: if True, also put back the RNG states
    :param strict: passed to model.load_state_dict (True means the saved weights must match the model exactly)
    :return: the whole checkpoint dict (epoch, best_metric, extras, ...)
    """
    # weights_only=False lets torch load everything in the file (the config
    # and the RNG states too, not only tensors). Only load checkpoints that
    # you made yourself.
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)

    # Restore each object but only if it was passed in and it was saved
    if model is not None and checkpoint.get("model_state_dict") is not None:
        model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if restore_rng:
        restore_rng_state(checkpoint.get("rng"))
    return checkpoint


def maybe_resume(save_dir, key, model, optimizer=None, scheduler=None, map_location="cpu", enabled=True):
    """
    Continue from `{key}_last.pt` if resuming is turned on and the file exists

    :param save_dir: run folder
    :param key: model key, for example seed0
    :param model: model to restore
    :param optimizer: optimizer to restore, or None
    :param scheduler: scheduler to restore, or None
    :param map_location: the device (CPU or GPU) to put the loaded tensors on
    :param enabled: whether resuming is turned on
    :return: dict with start_epoch, best_metric, no_improve, global_step, or None if there is nothing to resume
    """
    # Nothing to resume if it is turned off or there is no "last" checkpoint.
    path = last_path(save_dir, key)
    if not enabled or not os.path.exists(path):
        return None

    checkpoint = load_checkpoint(path, model=model, optimizer=optimizer, scheduler=scheduler, map_location=map_location,
                                 restore_rng=True)

    # Thethe checkpoint stores the epoch that just finished so we start at the next one
    last_epoch = checkpoint.get("epoch") or 0
    return {
        "start_epoch": last_epoch + 1,
        "best_metric": checkpoint.get("best_metric"),
        "no_improve": checkpoint.get("no_improve", 0),
        "global_step": checkpoint.get("global_step", 0),
    }


