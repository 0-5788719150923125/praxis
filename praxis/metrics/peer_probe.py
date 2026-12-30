"""Does it matter which experts a position retrieves?

Under a PEER feedforward (praxis/dense/peer.py) each position picks its experts by
product keys. This probe re-runs the validation batch with every pick read through
a fixed permutation of the bank: the keys still choose, the scores still weigh, but
each slot holds another expert, the same one at every loop. The bits lost are what
the match between keys and experts is worth.
"""

from typing import Dict

import torch
from torch import Tensor, nn

from praxis.dense.peer import ParameterEfficientExpertRetrieval
from praxis.metrics.fast_weights_probe import _flagged
from praxis.metrics.source_probe import _nll_bits


@torch.no_grad()
def retrieval_costs(
    model: nn.Module, input_ids: Tensor, aligned: bool = False
) -> Dict[str, Tensor]:
    """``val_peer_permuted``: bits per token lost with every retrieved expert
    swapped for another through a fixed permutation of the bank.

    Runs the uncompiled module. Empty when the model retrieves no experts."""
    model = getattr(model, "_orig_mod", model)
    modules = [
        m for m in model.modules() if isinstance(m, ParameterEfficientExpertRetrieval)
    ]
    if not modules:
        return {}
    base = _nll_bits(model, input_ids, aligned)
    if base is None:
        return {}
    with _flagged(modules, "permuted"):
        bits = _nll_bits(model, input_ids, aligned)
    return {} if bits is None else {"val_peer_permuted": bits - base}
