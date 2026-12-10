"""Vision encoders: pixels in, one token per image patch out.

The contract every encoder keeps, so objectives and fusions can be paired with
any of them: ``forward`` takes normalized pixels ``[N, 3, S, S]`` (mid gray is
0) and returns ``[N, grid * grid, width]``, where token ``i`` describes patch
``i`` of the ``grid x grid`` raster. ``S`` is ``--image-size``, the patch side is
``--image-patch-size`` and the depth is ``--vision-depth``; width and heads
follow ``--hidden-size`` and ``--num-heads``. Trained from scratch, with the
model.
"""

import math

import torch
from torch import Tensor, nn


class VisionEncoder(nn.Module):
    """Shared geometry for the encoders below."""

    def __init__(self, config):
        super().__init__()
        self.image_size = int(config.image_size)
        self.patch_size = int(config.image_patch_size)
        self.depth = int(config.vision_depth)
        self.width = int(config.hidden_size)
        if self.image_size % self.patch_size:
            raise ValueError(
                f"--image-size {self.image_size} is not a multiple of "
                f"--image-patch-size {self.patch_size}"
            )
        self.grid = self.image_size // self.patch_size

    @property
    def num_tokens(self) -> int:
        return self.grid * self.grid

    def extra_repr(self) -> str:
        return (
            f"image_size={self.image_size}, patch_size={self.patch_size}, "
            f"tokens={self.num_tokens}"
        )


class PatchTransformer(VisionEncoder):
    """A small ViT (Dosovitskiy et al., arXiv:2010.11929).

    Each patch is linearly embedded, a learned position is added, and
    ``--vision-depth`` pre-norm transformer layers mix the patches."""

    def __init__(self, config):
        super().__init__(config)
        heads = int(config.num_heads)
        self.patches = nn.Conv2d(
            3, self.width, self.patch_size, stride=self.patch_size
        )
        self.positions = nn.Parameter(torch.zeros(1, self.num_tokens, self.width))
        nn.init.normal_(self.positions, std=0.02)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                self.width,
                heads,
                4 * self.width,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(self.depth)
        )
        self.norm = nn.LayerNorm(self.width)

    def forward(self, pixels: Tensor) -> Tensor:
        x = self.patches(pixels).flatten(2).transpose(1, 2) + self.positions
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class ConvResidual(nn.Module):
    """``x + conv(gelu(norm(conv(x))))`` at one resolution."""

    def __init__(self, width: int):
        super().__init__()
        self.first = nn.Conv2d(width, width, 3, padding=1)
        self.norm = nn.GroupNorm(1, width)
        self.second = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.second(nn.functional.gelu(self.norm(self.first(x))))


class ConvGrid(VisionEncoder):
    """A strided convolution stack that ends on the patch grid.

    ``log2(patch size)`` stride-2 stages halve the image down to one cell per
    patch, widening toward ``--hidden-size``, then ``--vision-depth`` residual
    blocks run at that resolution. A cell sees only its neighborhood, so this
    is the local-features arm against the transformer's global mixing."""

    def __init__(self, config):
        super().__init__(config)
        stages = int(round(math.log2(self.patch_size)))
        if 2**stages != self.patch_size:
            raise ValueError(
                f"The conv encoder halves the image per stage, so "
                f"--image-patch-size must be a power of 2 (got {self.patch_size})"
            )
        layers = []
        channels = 3
        for i in range(stages):
            width = max(self.width // 2 ** (stages - 1 - i), 16)
            layers += [
                nn.Conv2d(channels, width, 3, stride=2, padding=1),
                nn.GroupNorm(1, width),
                nn.GELU(),
            ]
            channels = width
        if channels != self.width:
            layers.append(nn.Conv2d(channels, self.width, 1))
        self.stem = nn.Sequential(*layers)
        self.blocks = nn.Sequential(
            *(ConvResidual(self.width) for _ in range(self.depth))
        )
        self.norm = nn.LayerNorm(self.width)

    def forward(self, pixels: Tensor) -> Tensor:
        x = self.blocks(self.stem(pixels))
        return self.norm(x.flatten(2).transpose(1, 2))
