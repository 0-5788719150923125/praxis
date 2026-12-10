"""A unit's own previous loop, read inside the activation.

    y = f(a + alpha * (a - a_prev))

``a`` is the pre-activation at this execution of the module, ``a_prev`` the one
from its previous execution in the same solve, and ``alpha`` one learned weight
per unit, zero at init. In a recurrent stack the same module runs at every loop,
so ``a - a_prev`` is how far each unit moved since the last loop: a positive
``alpha`` pushes the unit further the same way, a negative one holds it back.

Continuous Thought Machines (Darlow et al., arXiv:2505.05522) give every neuron
a private model over its last M pre-activations. This is that read at M = 2
with one weight, which has two properties the general form does not:

  * ``alpha = 0`` is the wrapped activation, so an untrained model is exactly
    the model without the read.
  * At a fixed point ``a = a_prev`` and the read vanishes. A solved loop
    (``--halting-type equilibrium``) keeps its fixed points; only the path to
    them, and where a solve that stops early lands, can change.

History belongs to one solve. The decoder tracks the wrappers inside its loop
(``track``) and clears them at every solve (``begin_solve``). A wrapper nobody
tracks - a classifier head, an encoder - is the wrapped activation and holds no
parameter. The previous pre-activation is stored detached by default: under a
Jacobian-free solve only the last loop has a graph.

A unit must be the same unit at every loop. That holds for the hidden units of
a dense feedforward. It does not hold for PEER, whose activation axis is
retrieval rank.
"""

from contextlib import contextmanager
from typing import Any, Dict, Iterable, Iterator, Optional

import torch
from torch import Tensor, nn
from torch.nn.modules.lazy import LazyModuleMixin
from torch.nn.parameter import UninitializedParameter

_GROUP = {"group": "activation_history", "group_order": 93, "y_scale": "linear"}


class LoopHistoryActivation(LazyModuleMixin, nn.Module):
    """Wrap ``inner`` with a per-unit read of the previous loop's pre-activation.

    Args:
        inner: the activation to wrap.
        detach: store the previous pre-activation without its graph.
    """

    metric_descriptions = {
        "loop_history_alpha": {
            "description": (
                "Mean per-unit weight on the move since the previous loop. 0 at "
                "init; positive = units push further the way they last moved, "
                "negative = they hold back."
            ),
            "chart": {
                "title": "Loop History: Alpha",
                "y_label": "alpha",
                "order": 10,
                "series_group": "loop_history_alpha",
                "series_label": "mean",
                **_GROUP,
            },
        },
        "loop_history_alpha_abs": {
            "description": (
                "Mean absolute per-unit weight. Catches signs that cancel in the "
                "mean. Flat at 0 = the model does not read its previous loop."
            ),
            "chart": {
                "title": "Loop History: Alpha",
                "y_label": "alpha",
                "order": 11,
                "series_group": "loop_history_alpha",
                "series_label": "mean |alpha|",
                **_GROUP,
            },
        },
        "loop_history_pushing": {
            "description": (
                "Share of units with a positive weight (pushing along their last "
                "move); the rest hold back. 0 at init, where every weight is 0."
            ),
            "chart": {
                "title": "Loop History: Units Pushing",
                "y_label": "share of units",
                "order": 20,
                **_GROUP,
            },
        },
        "loop_history_move": {
            "description": (
                "How far the pre-activations moved since the previous loop, at "
                "the loop with gradient: the size of what there is to read."
            ),
            "chart": {
                "title": "Loop History: Size of the Read",
                "y_label": "norm / ||a||",
                "order": 30,
                "series_group": "loop_history_size",
                "series_label": "move since last loop",
                **_GROUP,
            },
        },
        "loop_history_shift": {
            "description": (
                "How far the read moves the pre-activations, at the loop with "
                "gradient. Large weights with a tiny shift = the loops nearly "
                "agree."
            ),
            "chart": {
                "title": "Loop History: Size of the Read",
                "y_label": "norm / ||a||",
                "order": 31,
                "series_group": "loop_history_size",
                "series_label": "shift applied",
                **_GROUP,
            },
        },
    }

    def __init__(self, inner: nn.Module, detach: bool = True) -> None:
        super().__init__()
        self.inner = inner
        self.detach = detach
        self.register_parameter("alpha", None)
        # The swap probe: the previous loop replaced by this one, so the read is 0.
        self.swapped = False
        self._previous: Optional[Tensor] = None
        self._readings: Optional[Tensor] = None

    @property
    def wants_keys(self) -> bool:
        return getattr(self.inner, "wants_keys", False)

    @property
    def tracked(self) -> bool:
        return self.alpha is not None

    def extra_repr(self) -> str:
        return f"tracked={self.tracked}, detach={self.detach}"

    def track(self) -> None:
        """Give this wrapper its weights. For a decoder that calls
        ``begin_solve`` at every solve; call before the first forward."""
        if self.alpha is None:
            self.alpha = UninitializedParameter()

    def begin_solve(self) -> None:
        self._previous = None

    def initialize_parameters(self, inputs: Tensor, *args: Any, **kwargs: Any) -> None:
        if isinstance(self.alpha, UninitializedParameter):
            self.alpha.materialize(
                inputs.shape[-1:], device=inputs.device, dtype=inputs.dtype
            )
            with torch.no_grad():
                self.alpha.zero_()

    def forward(self, inputs: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        if self.alpha is None:
            return self.inner(inputs, *args, **kwargs)
        if isinstance(self.alpha, UninitializedParameter):
            self.initialize_parameters(inputs)
        previous = self._previous
        self._previous = inputs.detach() if self.detach else inputs
        # The first execution of a solve has nothing to read, and a sequence
        # that changed length between loops has no unit-for-unit previous.
        if previous is None or previous.shape != inputs.shape or self.swapped:
            return self.inner(inputs, *args, **kwargs)
        move = inputs - previous
        shift = self.alpha.to(inputs.dtype) * move
        # The trained solve only; within it the last call is the loop that
        # carries gradient.
        if self.training and torch.is_grad_enabled():
            self._read(inputs, move, shift)
        return self.inner(inputs + shift, *args, **kwargs)

    @torch.no_grad()
    def _read(self, inputs: Tensor, move: Tensor, shift: Tensor) -> None:
        scale = inputs.detach().float().norm().clamp_min(1e-12)
        self._readings = torch.stack(
            [move.detach().float().norm() / scale, shift.detach().float().norm() / scale]
        )

    def training_metrics(self) -> Dict[str, float]:
        # Silent until the read has happened once: a wrapper that never sees a
        # second loop would report zeros and dilute the ones that do.
        if self._readings is None or not isinstance(self.alpha, nn.Parameter):
            return {}
        with torch.no_grad():
            alpha = self.alpha.detach().float()
            move, shift = self._readings.tolist()
            return {
                "loop_history_alpha": float(alpha.mean()),
                "loop_history_alpha_abs": float(alpha.abs().mean()),
                "loop_history_pushing": float((alpha > 0).float().mean()),
                "loop_history_move": move,
                "loop_history_shift": shift,
            }


def history_layers(root: nn.Module) -> Iterator[LoopHistoryActivation]:
    for module in root.modules():
        if isinstance(module, LoopHistoryActivation):
            yield module


def begin_solve(layers: Iterable[LoopHistoryActivation]) -> None:
    """Clear ``layers``' previous loop, so a solve never reads another solve's."""
    for module in layers:
        module.begin_solve()


@contextmanager
def history_swapped(root: nn.Module):
    """Replace every tracked wrapper's previous loop with the current one, for
    one block. Yields whether any wrapper under ``root`` is tracked."""
    layers = [module for module in history_layers(root) if module.tracked]
    for module in layers:
        module.swapped = True
    try:
        yield bool(layers)
    finally:
        for module in layers:
            module.swapped = False
