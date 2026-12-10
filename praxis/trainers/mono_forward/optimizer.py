"""One optimizer and one schedule per layer, for Mono-Forward.

Each layer (its ``LocalLayer`` and its projection ``M_i``) owns an optimizer and
a scheduler, and steps them the moment its own loss has been backpropagated,
before the next layer runs (arXiv:2501.09238, section 5.1). Whatever sits
outside the layers (an encoder, the classifier, the criterion) shares one more
optimizer, which the training loop steps at the end of the batch.

``LayerwiseOptimizer`` and ``LayerwiseScheduler`` present the set to the loop as
one optimizer and one scheduler: ``step`` covers the shared part only, while
``param_groups``, ``state``, ``zero_grad`` and the checkpoint state span them
all, so callbacks and checkpoints see every layer.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import torch.nn as nn


class _Parameters(nn.Module):
    """Holds parameters under their dotted names, for the optimizer builders,
    which read names to choose weight decay and update geometry."""

    def __init__(self, named):
        super().__init__()
        for name, p in named:
            self.register_parameter(name.replace(".", "__"), p)


def layer_groups(model) -> List[nn.Module]:
    """Each layer with its projection, as one module per layer."""
    return [
        nn.ModuleDict({"layer": layer, "projection": projection})
        for layer, projection in zip(model.decoder.locals, model.layer_projections)
    ]


def shared_parameters(model) -> nn.Module:
    """Every parameter outside the layers and their projections."""
    owned = {id(p) for group in layer_groups(model) for p in group.parameters()}
    shared = _Parameters(
        (name, p) for name, p in model.named_parameters() if id(p) not in owned
    )
    # Read by the builder to give the task weights their own learning rate;
    # set past nn.Module so its parameters are not registered twice.
    object.__setattr__(shared, "tasker", getattr(model, "tasker", None))
    return shared


class LayerwiseOptimizer:
    """Per-layer optimizers plus a shared one, presented as one optimizer."""

    def __init__(self, layers: List[Any], shared: Any):
        self.layers = layers
        self.shared = shared

    def shared_params(self) -> List[Any]:
        return [p for group in self.shared.param_groups for p in group["params"]]

    @property
    def _all(self) -> List[Any]:
        return [*self.layers, self.shared]

    @property
    def param_groups(self) -> List[Dict[str, Any]]:
        return [group for opt in self._all for group in opt.param_groups]

    @property
    def state(self) -> Dict[Any, Any]:
        merged: Dict[Any, Any] = {}
        for opt in self._all:
            merged.update(getattr(opt, "state", {}))
        return merged

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self._all:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self, closure: Callable = None):
        """Steps the shared optimizer; each layer stepped itself already."""
        return self.shared.step(closure) if closure else self.shared.step()

    def train(self) -> None:
        for opt in self._all:
            if hasattr(opt, "train"):
                opt.train()

    def eval(self) -> None:
        for opt in self._all:
            if hasattr(opt, "eval"):
                opt.eval()

    def state_dict(self) -> Dict[str, Any]:
        return {
            "layers": [opt.state_dict() for opt in self.layers],
            "shared": self.shared.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        for opt, saved in zip(self.layers, state["layers"], strict=True):
            opt.load_state_dict(saved)
        self.shared.load_state_dict(state["shared"])


class LayerwiseScheduler:
    """Per-layer schedulers plus the shared one's, presented as one scheduler."""

    def __init__(self, layers: List[Any], shared: Any):
        self.layers = layers
        self.shared = shared

    def step(self) -> None:
        """Steps the shared schedule; each layer steps its own after its update."""
        self.shared.step()

    def get_last_lr(self) -> List[float]:
        return self.layers[0].get_last_lr()

    def state_dict(self) -> Dict[str, Any]:
        return {
            "layers": [s.state_dict() for s in self.layers],
            "shared": self.shared.state_dict(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        for s, saved in zip(self.layers, state["layers"], strict=True):
            s.load_state_dict(saved)
        self.shared.load_state_dict(state["shared"])


def build_layerwise(model, make_optimizer: Callable, make_scheduler: Callable):
    """``(LayerwiseOptimizer, LayerwiseScheduler)`` for a model with
    ``layer_projections``; ``make_optimizer(module)`` and
    ``make_scheduler(optimizer)`` build one of each, as for a whole model."""
    layers = [make_optimizer(group) for group in layer_groups(model)]
    shared = make_optimizer(shared_parameters(model))
    optimizer = LayerwiseOptimizer(layers, shared)
    scheduler = LayerwiseScheduler(
        [make_scheduler(opt) for opt in layers], make_scheduler(shared)
    )
    return optimizer, scheduler
