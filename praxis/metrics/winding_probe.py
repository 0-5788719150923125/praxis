"""Does the model use the route it walks?

Under ``--winding`` every position reads the route its document has taken around two
loops (praxis/winding/figure_eight.py). This probe re-runs the batch with the reads
gone, with the fold taken out, so the route can only count its trips and no longer
order them, and with patterns picked without the stored support vectors.
"""

from typing import Dict

import torch
from torch import Tensor, nn

from praxis.metrics.source_probe import _nll_bits
from praxis.winding.figure_eight import FigureEight


@torch.no_grad()
def winding_costs(
    model: nn.Module, input_ids: Tensor, aligned: bool = False
) -> Dict[str, Tensor]:
    """``val_winding_{off,flat,unadvised}``: bits per token lost without the reads, the
    fold, and the stored vectors' say in the pattern.

    Runs the uncompiled module. Empty when the model walks no route or emits no
    per-token logits."""
    model = getattr(model, "_orig_mod", model)
    routes = [m for m in model.modules() if isinstance(m, FigureEight)]
    if not routes:
        return {}
    base = _nll_bits(model, input_ids, aligned)
    if base is None:
        return {}
    costs = {}
    for name, flag, value, usual in (
        ("off", "limit", 0, None),
        ("flat", "flat", True, False),
        ("unadvised", "unadvised", True, False),
    ):
        for route in routes:
            setattr(route, flag, value)
        try:
            costs[f"val_winding_{name}"] = _nll_bits(model, input_ids, aligned) - base
        finally:
            for route in routes:
                setattr(route, flag, usual)
    return costs
