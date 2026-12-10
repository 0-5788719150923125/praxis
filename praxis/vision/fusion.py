"""Fusions: how image tokens reach the language model's sequence.

The contract: ``forward(inputs [B, L, H], memory [B, M, H], visible [B, L, M])``
returns the new ``inputs``. ``visible`` says which image tokens each position
may read; the caller has already applied document boundaries and causality.
A position that sees nothing must come back unchanged.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class GatedCrossAttention(nn.Module):
    """Cross-attention from the sequence to image tokens, behind a tanh gate.

    As in Flamingo (Alayrac et al., arXiv:2204.14198), the gate starts at zero,
    so switching vision on leaves the text model exactly as it was until the
    gate learns to open. Every query also sees a null slot (zero key, zero
    value), which is where attention goes when no image is visible or none is
    worth reading; its share is the ``vision_image_attention`` reading."""

    def __init__(self, config):
        super().__init__()
        self.width = int(config.hidden_size)
        self.heads = int(config.num_heads)
        if self.width % self.heads:
            raise ValueError(
                f"--hidden-size {self.width} is not divisible by --num-heads {self.heads}"
            )
        self.norm = nn.LayerNorm(self.width)
        self.query = nn.Linear(self.width, self.width, bias=False)
        self.key_value = nn.Linear(self.width, 2 * self.width, bias=False)
        self.output = nn.Linear(self.width, self.width, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))
        self._image_attention = None

    def forward(self, inputs: Tensor, memory: Tensor, visible: Tensor) -> Tensor:
        B, L, H = inputs.shape
        heads, dim = self.heads, H // self.heads
        q = self.query(self.norm(inputs)).view(B, L, heads, dim).transpose(1, 2)
        k, v = self.key_value(memory).chunk(2, dim=-1)
        k = k.view(B, -1, heads, dim).transpose(1, 2)
        v = v.view(B, -1, heads, dim).transpose(1, 2)

        scores = (q @ k.transpose(-1, -2)) / math.sqrt(dim)
        scores = scores.masked_fill(~visible[:, None], float("-inf"))
        # The null slot's score is q . 0 = 0, appended as a column.
        null = scores.new_zeros(B, heads, L, 1)
        weights = torch.cat([scores, null], dim=-1).float().softmax(dim=-1)
        weights = weights.to(v.dtype)
        mixed = weights[..., :-1] @ v
        out = self.output(mixed.transpose(1, 2).reshape(B, L, H))

        sees = visible.any(dim=-1)
        if sees.any():
            on_images = 1.0 - weights[..., -1].detach().float().mean(dim=1)
            self._image_attention = on_images[sees].mean()
        return inputs + torch.tanh(self.gate) * out

    def training_metrics(self) -> dict:
        out = {"vision_gate": float(torch.tanh(self.gate.detach()).item())}
        if self._image_attention is not None:
            out["vision_image_attention"] = float(self._image_attention.item())
        return out
