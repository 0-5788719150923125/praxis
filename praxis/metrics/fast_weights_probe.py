"""Does the model use its fast weights?

Under ``--fast-weights`` the decoder adds a read of corrections written during
the forward pass (praxis/fast_weights). The read's size says how much it moves
the state, not whether that matters. This probe re-runs the batch with the read
switched off and reports the bits lost. Under ``hinge_hashed`` it also re-runs
with every write stored in every head: what the model gets from the uneven
split the hash imposes. Under ``hinge_tempered`` it re-runs with every head at
the heads' mean temperature: what the model gets from heads that chose
different selectivities.
"""

from contextlib import contextmanager
from typing import Any, Dict, List

import torch
from torch import Tensor, nn

from praxis.fast_weights.hinge import HingeFastWeights
from praxis.metrics.source_probe import _nll_bits


def _fast_weights(model: nn.Module) -> List[HingeFastWeights]:
    return [m for m in model.modules() if isinstance(m, HingeFastWeights)]


@contextmanager
def _flagged(modules: List[Any], flag: str):
    for module in modules:
        setattr(module, flag, True)
    try:
        yield
    finally:
        for module in modules:
            setattr(module, flag, False)


@torch.no_grad()
def fast_weights_costs(
    model: nn.Module, input_ids: Tensor, aligned: bool = False
) -> Dict[str, Tensor]:
    """``val_fast_weights_swap``: bits per token lost with the read off.
    ``val_fast_weights_unhashed``: bits lost with hashed routing replaced by
    every head storing every write (hashed profiles only).
    ``val_fast_weights_pooled``: bits lost with every head at the heads' mean
    temperature (tempered profiles only).
    ``val_fast_weights_witness``: bits lost when each row reads another row's
    witness record (witnessed profiles only).

    Runs the uncompiled module. Empty when the model has no fast weights or
    emits no per-token logits."""
    model = getattr(model, "_orig_mod", model)
    modules = _fast_weights(model)
    if not modules:
        return {}
    base = _nll_bits(model, input_ids, aligned)
    if base is None:
        return {}
    costs: Dict[str, Tensor] = {}
    with _flagged(modules, "off"):
        off = _nll_bits(model, input_ids, aligned)
    if off is not None:
        costs["val_fast_weights_swap"] = off - base
    hashed = [m for m in modules if m.routing == "hashed"]
    if hashed:
        with _flagged(hashed, "unhashed"):
            unhashed = _nll_bits(model, input_ids, aligned)
        if unhashed is not None:
            costs["val_fast_weights_unhashed"] = unhashed - base
    witnesses = [m.witness for m in modules if m.witness is not None]
    if witnesses:
        with _flagged(witnesses, "shuffled"):
            shuffled = _nll_bits(model, input_ids, aligned)
        if shuffled is not None:
            costs["val_fast_weights_witness"] = shuffled - base
    tempered = [m for m in modules if m.grade == "tempered"]
    if tempered:
        with _flagged(tempered, "pooled"):
            pooled = _nll_bits(model, input_ids, aligned)
        if pooled is not None:
            costs["val_fast_weights_pooled"] = pooled - base
    return costs
