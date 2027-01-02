"""Cautious updates that leave untouched rows out of the rescale.

A cautious optimizer zeroes each element whose update disagrees with its
gradient, then scales the survivors up by ``numel / kept`` so the mean step
holds. ``pytorch_optimizer`` counts every element of the tensor in ``numel``.
On a lookup table (a PEER bank, a token table) most rows get no gradient in a
step, so they count as disagreeing, and the few rows that were read take steps
hundreds of times the learning rate: on omega's 65,536-expert bank, with under
1% of experts read per step, a used expert grew to a norm of 3,511 against a
median of 1.4.

Here only rows that received a gradient count toward ``numel``. For a dense
gradient every row is touched and the rescale is the library's own.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def cautious_over_touched_rows(update: torch.Tensor, grad: torch.Tensor) -> None:
    """Mask ``update`` where it disagrees with ``grad``, in place, rescaled over
    the rows that received a gradient."""
    mask = (update * grad > 0).to(grad.dtype)
    if grad.ndim >= 2:
        touched = grad.reshape(grad.shape[0], -1).ne(0).any(dim=1)
        counted = touched.sum() * (grad.numel() // grad.shape[0])
    else:
        counted = grad.numel()
    mask.mul_(counted / (mask.sum() + 1))
    update.mul_(mask)


def install(optimizer) -> None:
    """Give every ``pytorch_optimizer`` optimizer inside ``optimizer`` (a
    composite's primary and secondary included) the row-aware rescale."""
    if optimizer is None:
        return
    if hasattr(optimizer, "apply_cautious"):
        optimizer.apply_cautious = cautious_over_touched_rows
    for part in ("primary", "secondary"):
        install(getattr(optimizer, part, None))
