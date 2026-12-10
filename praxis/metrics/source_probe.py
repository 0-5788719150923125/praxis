"""Does the model read its mixed K/V sources?

Under ``--kv-mixing`` each attention layer builds its keys and values from a
learned mix of several states (praxis/attention/source_mixing.py). The router's
weights say how the mix is formed, not whether the result matters: a weight on
a source that always equals the layer's own input changes nothing. This probe
re-runs the batch with every other source replaced by the layer's own input and
reports the bits lost. The router still runs, so a mix that only rescales the
own input costs nothing here.
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.attention.source_mixing import sources_swapped


def _nll_bits(model: nn.Module, input_ids: Tensor, aligned: bool) -> Optional[Tensor]:
    labels = input_ids if aligned else input_ids[:, 1:].contiguous()
    logits = getattr(model(input_ids=input_ids, labels=labels), "logits", None)
    if logits is None or logits.dim() != 3:
        return None
    if not aligned:
        logits = logits[..., :-1, :]
    if logits.shape[:-1] != labels.shape:
        return None
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        labels.reshape(-1),
        reduction="none",
    ).view(labels.shape).mean() / math.log(2.0)


@torch.no_grad()
def source_swap_cost(
    model: nn.Module, input_ids: Tensor, aligned: bool = False
) -> Optional[Tensor]:
    """Bits per token lost when every mixed source is the layer's own input.

    Runs the uncompiled module. None when no layer mixes, or the model emits no
    per-token logits."""
    model = getattr(model, "_orig_mod", model)
    with sources_swapped(model) as any_mixing:
        if not any_mixing:
            return None
    base = _nll_bits(model, input_ids, aligned)
    if base is None:
        return None
    with sources_swapped(model):
        swapped = _nll_bits(model, input_ids, aligned)
    if swapped is None:
        return None
    return swapped - base
