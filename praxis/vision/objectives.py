"""Vision objectives: what trains the encoder besides the language loss.

The language loss only reaches the encoder through the fusion's gate, which
starts closed, so on its own it teaches an untrained encoder nothing until the
gate opens. An objective gives the encoder its own signal from the first step.
The contract: ``forward(encoder, pixels)`` returns a scalar loss, added to the
model's loss as the ``vision`` term.
"""

import torch
from torch import Tensor, nn


def patchify(pixels: Tensor, patch: int) -> Tensor:
    """``[N, 3, S, S]`` to ``[N, grid * grid, 3 * patch * patch]``, raster order."""
    N, C, S, _ = pixels.shape
    grid = S // patch
    x = pixels.view(N, C, grid, patch, grid, patch)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(N, grid * grid, C * patch * patch)


class MaskedPatchReconstruction(nn.Module):
    """Hide most patches and predict their pixels (SimMIM, Xie et al.,
    arXiv:2111.09886).

    Hidden patches are filled with mid gray in the input, so it works with any
    encoder that keeps the one-token-per-patch contract, convolutional ones
    included. A linear map from each token predicts its patch; the loss is the
    mean squared error over hidden patches alone."""

    def __init__(self, config, encoder: nn.Module, mask_ratio: float = 0.6):
        super().__init__()
        self.mask_ratio = float(mask_ratio)
        self.patch = encoder.patch_size
        self.pixels = nn.Linear(encoder.width, 3 * self.patch * self.patch)
        self._loss = None

    def forward(self, encoder: nn.Module, pixels: Tensor) -> Tensor:
        N = pixels.size(0)
        tokens = encoder.num_tokens
        hidden = torch.rand(N, tokens, device=pixels.device) < self.mask_ratio
        # At least one hidden patch per image, so every image is scored.
        hidden[torch.arange(N), torch.randint(tokens, (N,))] = True
        grid = encoder.grid
        cover = hidden.view(N, 1, grid, 1, grid, 1).expand(
            N, 1, grid, self.patch, grid, self.patch
        )
        cover = cover.reshape(N, 1, grid * self.patch, grid * self.patch)
        predicted = self.pixels(encoder(pixels.masked_fill(cover, 0.0)))
        error = (predicted - patchify(pixels, self.patch)).pow(2).mean(dim=-1)
        loss = error[hidden].mean()
        self._loss = loss.detach()
        return loss

    def training_metrics(self) -> dict:
        if self._loss is None:
            return {}
        return {"vision_reconstruction": float(self._loss.item())}
