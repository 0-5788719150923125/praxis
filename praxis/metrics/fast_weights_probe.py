"""Does the model use its fast weights?

Under ``--fast-weights`` the decoder adds a read of corrections written during
the forward pass (praxis/fast_weights). The read's size says how much it moves
the state, not whether that matters. This probe re-runs the batch with the read
switched off and reports the bits lost. Under ``hinge_hashed`` it also re-runs
with every write stored in every head: what the model gets from the uneven
split the hash imposes. Under ``hinge_tempered`` it re-runs with every head at
the heads' mean temperature: what the model gets from heads that chose
different selectivities. Under ``hinge_enclave`` it re-runs four more times: with
every write weighted the same, with the age windows flattened, with each row
reading another row's enclave signals, and with the grader's line held straight.
Under ``hinge_cached`` it re-runs with the cache closed, and with every position
handed another set than the one it chose. Under ``hinge_ghosted`` it re-runs with what
the cache passed on swapped for its ghost, with the judge skipped, and with the edit
taken out.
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
    ``val_fast_weights_ungraded``: bits lost when every write gets the running
    mean grade, so the positions the grade selects stop mattering (enclave only).
    ``val_fast_weights_unwindowed``: bits lost when each reader's total weight is
    spread over its writes with no regard to age (windowed profiles only).
    ``val_fast_weights_enclave``: bits lost when each row reads another row's
    forecast, surprise and agreement (enclave only).
    ``val_fast_weights_straight``: bits lost when the grader is held where its
    running statistics put it, unbent by the document's misses (bent profiles only).
    ``val_fast_weights_cache``: bits lost with the cache of earlier documents'
    support vectors closed (cached profiles only).
    ``val_fast_weights_cache_shuffled``: bits lost when the set a position chose is
    swapped for another, so it matters what the sets say (cached profiles only).
    ``val_fast_weights_exchange``: bits lost when positions read the cache without
    conversing with it first (hinge_exchange only).
    ``val_fast_weights_ghosted``, ``_unjudged`` and ``_unedited``: bits lost when the
    answer that got through is moved to the wrong seats, when the plain answer always
    gets through, and when the model's edit is the plain answer (hinge_ghosted only).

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

    def cost(name: str, parts: List[Any], flag: str) -> None:
        if not parts:
            return
        with _flagged(parts, flag):
            bits = _nll_bits(model, input_ids, aligned)
        if bits is not None:
            costs[f"val_fast_weights_{name}"] = bits - base

    enclaves = [m for m in modules if m.enclave is not None]
    cost("swap", modules, "off")
    cost("unhashed", [m for m in modules if m.routing == "hashed"], "unhashed")
    cost("witness", [m.witness for m in modules if m.witness is not None], "shuffled")
    cost("pooled", [m for m in modules if m.grade == "tempered"], "pooled")
    cost("ungraded", enclaves, "ungraded")
    cost("unwindowed", [m for m in modules if m.log_width is not None], "unwindowed")
    cost("enclave", [m.enclave for m in enclaves], "shuffled")
    cost("straight", [m.enclave for m in enclaves if m.enclave.bend], "straight")
    caches = [m.cache for m in modules if m.cache is not None]
    cost("cache", caches, "off")
    cost("cache_shuffled", caches, "shuffled")
    cost("exchange", [c for c in caches if c.exchange], "silent")
    judges = [c.judge for c in caches if c.judge is not None]
    for flag in ("ghosted", "unjudged", "unedited"):
        cost(flag, judges, flag)
    return costs
