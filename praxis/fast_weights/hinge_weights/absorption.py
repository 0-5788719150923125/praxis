"""Members the model no longer misses leave the cache: their lesson is in the weights.

A support vector is stored where the model missed. Training can later teach the weights
the same thing, and then the stored vector says nothing the model does not already
know, though no rule that compares stored vectors with each other can see it. So every
``ABSORB_EVERY`` training steps, the model reads each member's text again, as a
sequence of its own, and scores the tokens at its end that were missed, in bits. It
reads stretches of ordinary text from the training batch the same way, each the length
of the window and scored on as many tokens at its end. A member whose bits are at or
under the ordinary median leaves (``SupportCache.let_absorbed_go``).

Both sides are read alike, from the same few tokens with no document before them, so
what decides is how hard the missed tokens are for today's model, against ordinary
tokens read the same way. The reading runs without gradient and in evaluation mode,
where the cache admits nothing.
"""

import math
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.fast_weights.hinge_weights.cache import SPAN, SupportCache

# Training steps between two checks.
ABSORB_EVERY: int = 256


def _tail_bits(
    model: nn.Module, tokens: Tensor, tail: Tensor, aligned: bool
) -> Optional[Tensor]:
    """Mean bits per token over the last ``tail`` [N] tokens of each row of ``tokens``."""
    labels = tokens if aligned else tokens[:, 1:].contiguous()
    logits = getattr(model(input_ids=tokens, labels=labels), "logits", None)
    if logits is None or logits.dim() != 3:
        return None
    if not aligned:
        logits = logits[..., :-1, :]
    if logits.shape[:-1] != labels.shape:
        return None
    nats = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        labels.reshape(-1),
        reduction="none",
    ).view(labels.shape)
    place = torch.arange(labels.size(1), device=labels.device)
    scored = (place.view(1, -1) >= labels.size(1) - tail.view(-1, 1)).to(nats.dtype)
    return (nats * scored).sum(-1) / scored.sum(-1).clamp_min(1) / math.log(2.0)


def _ordinary(input_ids: Tensor, count: int, generator: torch.Generator) -> Tensor:
    """``count`` stretches of ``SPAN`` tokens from random places in the batch."""
    rows, length = input_ids.shape
    row = torch.randint(rows, (count,), generator=generator)
    start = torch.randint(length - SPAN + 1, (count,), generator=generator)
    index = start.view(-1, 1) + torch.arange(SPAN)
    return input_ids[row.view(-1, 1).to(input_ids.device), index.to(input_ids.device)]


@torch.no_grad()
def absorb(model: nn.Module, input_ids: Tensor, aligned: bool, step: int) -> None:
    """Check every absorbing cache in ``model`` against the batch ``input_ids``."""
    model = getattr(model, "_orig_mod", model)
    caches: List[SupportCache] = [
        m for m in model.modules() if isinstance(m, SupportCache) and m.absorb
    ]
    if not caches or input_ids.size(1) < SPAN:
        return
    training = model.training
    model.eval()
    try:
        for cache in caches:
            found = cache.windows()
            if found is None:
                continue
            tokens, missed, slot, member = found
            draw = torch.Generator().manual_seed(step)
            usual = _ordinary(input_ids, len(tokens), draw).to(tokens.dtype)
            bits = _tail_bits(
                model,
                torch.cat([tokens, usual.to(tokens.device)]),
                torch.cat([missed, missed]),
                aligned,
            )
            if bits is None:
                continue
            held, ordinary = bits[: len(tokens)], bits[len(tokens) :]
            cache.let_absorbed_go(slot, member, held, ordinary)
    finally:
        model.train(training)
