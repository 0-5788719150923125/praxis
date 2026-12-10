"""Does the model read its previous loop?

Under ``activation_type: {type: loop_history}`` each tracked activation shifts
its pre-activations by a learned weight on their move since the previous loop
(praxis/activations/loop_history.py). The weights say how the read is formed,
not whether the result matters. This probe re-runs the batch with every
previous loop replaced by the current one, which makes the read zero, and
reports the bits lost.
"""

from typing import Optional

import torch
from torch import Tensor, nn

from praxis.activations.loop_history import history_swapped
from praxis.metrics.source_probe import _nll_bits


@torch.no_grad()
def history_swap_cost(
    model: nn.Module, input_ids: Tensor, aligned: bool = False
) -> Optional[Tensor]:
    """Bits per token lost when no activation reads its previous loop.

    Runs the uncompiled module. None when no activation is tracked, or the model
    emits no per-token logits."""
    model = getattr(model, "_orig_mod", model)
    with history_swapped(model) as any_tracked:
        if not any_tracked:
            return None
    base = _nll_bits(model, input_ids, aligned)
    if base is None:
        return None
    with history_swapped(model):
        swapped = _nll_bits(model, input_ids, aligned)
    if swapped is None:
        return None
    return swapped - base
