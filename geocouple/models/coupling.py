from contextlib import contextmanager
import torch
import torch.nn as nn


class Coupling(nn.Module):
    """
    A named, learned coupling for one encoding.

    :param name: name used to find this coupling later (e.g. "edge_bias")
    :param n: how many numbers it holds (1, or the number of heads for one value per head)
    :param init: starting value of every number
    """

    def __init__(self, name, n=1, init=0.0):
        super().__init__()
        self.name = name
        # n learned numbers, all starting at `init`
        self.value = nn.Parameter(torch.full((n,), float(init)))
        # on/off switch. persistent=False means it is not saved in checkpoints
        self.register_buffer("active", torch.tensor(True), persistent=False)

    def forward(self):
        """
        :return: the coupling value, or zeros if the coupling is switched off
        """
        if bool(self.active):
            return self.value
        return torch.zeros_like(self.value)

    def extra_repr(self):
        # text shown when the model is printed
        return f"name={self.name!r}, n={self.value.numel()}"


def named_couplings(model):
    """
    Find every Coupling inside a model.

    :param model: any nn.Module
    :return: dict name -> Coupling
    """
    couplings = {}
    for module in model.modules():
        if isinstance(module, Coupling):
            couplings[module.name] = module
    return couplings


def coupling_values(model):
    """
    A copy of the current coupling values. Later training does not change the copy.

    :param model: any nn.Module
    :return: dict name -> 1-D numpy array
    """
    values = {}
    for name, coupling in named_couplings(model).items():
        values[name] = coupling.value.detach().cpu().numpy().copy()
    return values


@contextmanager
def ablate(model, names, heads=None, scale=0.0):
    """
        with ablate(model, ["inject"]):
            score = evaluate(model)   # "inject" is 0 here
        # here "inject" has its trained value again

    scale=0 is a zero ablation. Other scales are for the rescaling test. If a coupling
    matters, the score should decrease as the coupling moves away from its
    trained value, and decrease more the further it moves.

    :param model: the model that has the couplings
    :param names: list of coupling names, or "all" for every coupling
    :param heads: optional list of heads. if given, only those entries of a per-head coupling are scaled
    :param scale: factor for the trained value (0 = zero ablation, 1 = no change)
    """
    couplings = named_couplings(model)

    # "all", alone or inside a list, means every coupling
    if names == "all":
        names = list(couplings)
    elif isinstance(names, (list, tuple)) and "all" in names:
        names = list(couplings)

    saved_values = {}
    try:
        for name in names:
            coupling = couplings[name]
            saved_values[name] = coupling.value.detach().clone()
            with torch.no_grad():
                if heads is None or coupling.value.numel() == 1:
                    # scale the whole coupling
                    coupling.value.mul_(float(scale))
                else:
                    # scale only the chosen heads
                    coupling.value[list(heads)] *= float(scale)
        yield
    finally:
        # finally runs even after an error, so the trained values always come back
        with torch.no_grad():
            for name, saved_value in saved_values.items():
                couplings[name].value.copy_(saved_value)