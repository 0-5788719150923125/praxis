"""What do the loops a position buys get it?

Under an effort profile (praxis/fast_weights/hinge_weights/effort.py) each position buys its own
share of the solve. This probe re-runs the batch at every level and reports the bits
lost against the full solve. At the tightest budget it also hands every position
another's bid, so the same loops go to the wrong places: what that costs is what the
forecasts are worth. And it runs the full solve without the chain of thought, and
without the purchases its layers sell (praxis/ladders.py).
"""

from typing import Dict

import torch
from torch import Tensor, nn

from praxis.fast_weights.hinge_weights.effort import EFFORT, Effort
from praxis.ladders import by_name, ladders
from praxis.metrics.source_probe import _nll_bits


@torch.no_grad()
def effort_costs(
    model: nn.Module, input_ids: Tensor, aligned: bool = False
) -> Dict[str, Tensor]:
    """``val_effort_{low,medium,high}``: bits per token lost against ``max``.
    ``val_effort_misplaced``: bits lost at ``low`` when positions buy on each other's
    bids. ``val_effort_unthought``: bits lost at ``max`` without the chain of thought.
    ``val_effort_{name}_none`` and ``_first``: bits lost at ``max`` when nobody may buy
    the ladder ``name``, and when they may only buy its first rung.

    Runs the uncompiled module. Empty when the model sells no effort or emits no
    per-token logits."""
    model = getattr(model, "_orig_mod", model)
    efforts = [m for m in model.modules() if isinstance(m, Effort)]
    if not efforts:
        return {}
    levels = [effort.level for effort in efforts]

    def bits(level: str, flag: str = ""):
        for effort in efforts:
            effort.level = level
            if flag:
                setattr(effort, flag, True)
        try:
            return _nll_bits(model, input_ids, aligned)
        finally:
            for effort, before in zip(efforts, levels):
                effort.level = before
                if flag:
                    setattr(effort, flag, False)

    full = bits("max")
    if full is None:
        return {}
    spent = {name: bits(name) for name in EFFORT if name != "max"}
    costs = {f"val_effort_{name}": value - full for name, value in spent.items()}
    costs["val_effort_misplaced"] = bits("low", "blind") - spent["low"]
    costs["val_effort_unthought"] = bits("max", "silent") - full
    for name, group in by_name(ladders(model)):
        for label, limit in (("none", 0), ("first", 1)):
            for module in group:
                module.limit = limit
            try:
                costs[f"val_effort_{name}_{label}"] = bits("max") - full
            finally:
                for module in group:
                    module.limit = None
    return costs
