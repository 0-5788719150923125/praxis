"""Does the model read its images?

The fusion gate and the attention share say how much image signal enters the
sequence, not whether it helps: a gate can open onto features that carry
nothing. This probe re-scores a training batch with every image moved to
another document's slot and reports the bits per token lost on the answers
those images condition. A model that ignores its images loses nothing; one that
reads them pays for every wrong picture.
"""

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def conditioned_targets(
    input_ids: Tensor, block_ids: Optional[Tensor], image_offsets: Tensor
) -> Tensor:
    """``[B, N - 1]``: is target token ``i + 1`` predicted with an image in view?

    Token ``i`` is in view of image ``k`` when it is at or past the image's
    offset and in the same document (``praxis/vision/module.py``)."""
    B, N = input_ids.shape
    positions = torch.arange(N, device=input_ids.device)
    valid = image_offsets >= 0
    start = image_offsets.clamp(min=0)
    seen = valid[:, None, :] & (positions[None, :, None] >= start[:, None, :])
    if block_ids is not None:
        image_block = block_ids.gather(1, start.clamp(max=N - 1))
        seen = seen & (block_ids[:, :, None] == image_block[:, None, :])
        seen = seen & (start < N)[:, None, :]
    return seen.any(dim=-1)[:, 1:]


def _bits(model: nn.Module, fields: dict, targets: Tensor) -> Optional[float]:
    input_ids = fields["input_ids"]
    labels = input_ids[:, 1:].contiguous()
    logits = getattr(model(labels=labels, **fields), "logits", None)
    if logits is None or logits.dim() != 3 or logits.size(1) != input_ids.size(1):
        return None
    nll = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)).float(),
        labels.reshape(-1),
        reduction="none",
    ).view(labels.shape)
    return float(nll[targets].mean() / math.log(2.0))


@torch.no_grad()
def image_swap_gain(model: nn.Module, fields: dict) -> Optional[float]:
    """Bits per answer token saved by each document's own image over another's.

    ``fields`` is the trainer's model-kwargs dict for one batch. None when the
    batch holds fewer than two images (nothing to swap) or no scored token sees
    one. Scores answer tokens when the batch marks them (``assistant_mask``),
    every image-conditioned token otherwise."""
    model = getattr(model, "_orig_mod", model)
    images, offsets = fields.get("images"), fields.get("image_offsets")
    if images is None or offsets is None:
        return None
    valid = offsets >= 0
    if int(valid.sum()) < 2:
        return None
    targets = conditioned_targets(fields["input_ids"], fields.get("block_ids"), offsets)
    answers = fields.get("assistant_mask")
    if answers is not None and (targets & (answers[:, 1:] != 0)).any():
        targets = targets & (answers[:, 1:] != 0)
    if not targets.any():
        return None
    own = _bits(model, fields, targets)
    swapped = images.clone()
    swapped[valid] = images[valid].roll(1, dims=0)
    other = _bits(model, {**fields, "images": swapped}, targets)
    if own is None or other is None:
        return None
    return other - own
