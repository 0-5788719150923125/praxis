"""The vision module a model carries: an encoder, a projection into the model's
width, a fusion into the sequence and an optional self-supervised objective,
all trained with the model.

Where an image sits: each image has an OFFSET, the index of the first token it
may inform. A sequence position reads an image when the position's last input
token is at or past ``offset - 1`` (so its prediction is of tokens at or past
the offset) and lies in the same packed document. The packer places a
document's images at its first token, the way the Cauldron lays its images
before the text; a document cut across two rows takes its images along at
offset 0 of the next.

At generation the images come from :meth:`Vision.conditioned`, which holds
them for every row of every forward inside it, at offset 0: a generation
prompt is one conversation, and every decoding path (sampling, speculative,
diffusion) runs through the same forward.
"""

import contextlib
import threading
from typing import Iterable, Optional

import torch
from torch import Tensor, nn

from praxis.vision.images import load_image

# Per-thread image context, keyed by module id, so a training forward on one
# thread never reads a chat request's images on another.
_LOCAL = threading.local()


def _contexts() -> dict:
    contexts = getattr(_LOCAL, "contexts", None)
    if contexts is None:
        contexts = _LOCAL.contexts = {}
    return contexts


class Vision(nn.Module):
    """Builds and runs one vision profile; see the ``vision`` registry."""

    metric_descriptions = {
        "vision_gate": {
            "description": (
                "tanh of the fusion gate. Starts at 0 (images ignored); how far it "
                "opens is how much the model lets images in."
            ),
            "chart": {
                "title": "Vision Gate",
                "y_label": "tanh(gate)",
                "group": "vision",
                "group_order": 85,
                "order": 10,
            },
        },
        "vision_image_attention": {
            "description": (
                "Share of cross-attention on image tokens rather than the null slot, "
                "over positions that can see an image."
            ),
            "chart": {
                "title": "Attention On Images",
                "y_label": "share",
                "group": "vision",
                "order": 20,
            },
        },
        "vision_reconstruction": {
            "description": (
                "Masked-patch reconstruction error of the encoder's own objective "
                "(normalized pixels, mean squared). Falling = the encoder is "
                "learning image structure."
            ),
            "chart": {
                "title": "Patch Reconstruction",
                "y_label": "MSE",
                "group": "vision",
                "order": 30,
            },
        },
        "vision_images": {
            "description": "Images in the last training microbatch.",
            "chart": {
                "title": "Images Per Microbatch",
                "y_label": "images",
                "group": "vision",
                "order": 40,
            },
        },
        "vision_image_gain": {
            "description": (
                "Bits per answer token saved by each document's own image over "
                "another's, every few training steps. 0 = images are not used."
            ),
            "chart": {
                "title": "Image Gain (own vs swapped)",
                "y_label": "bits per token",
                "group": "vision",
                "order": 50,
            },
        },
    }

    def __init__(self, config, encoder, fusion, objective=None):
        super().__init__()
        if getattr(config, "mono_type", None):
            raise ValueError(
                "--vision-type is wired into the model's own forward, which "
                "Mono-Forward does not run; pick one."
            )
        self.encoder = encoder(config)
        self.image_size = self.encoder.image_size
        width = int(config.hidden_size)
        self.projection = nn.Sequential(
            nn.LayerNorm(self.encoder.width), nn.Linear(self.encoder.width, width)
        )
        self.fusion = fusion(config)
        self.objective = (
            objective(config, self.encoder) if objective is not None else None
        )
        self._images_seen = None
        self.probe_metrics = {}

    # ------------------------------------------------------------------
    # Images in
    # ------------------------------------------------------------------

    def prepare(self, images: Iterable[bytes]) -> Tensor:
        """``uint8 [K, 3, S, S]`` from encoded image bytes, at this run's size."""
        pixels = [load_image(data, self.image_size) for data in images]
        if not pixels:
            return torch.zeros(0, 3, self.image_size, self.image_size, dtype=torch.uint8)
        return torch.stack(pixels)

    @contextlib.contextmanager
    def conditioned(self, pixels: Optional[Tensor]):
        """Every forward inside this block, on this thread, sees ``pixels``."""
        contexts = _contexts()
        key = id(self)
        previous = contexts.get(key)
        has_images = pixels is not None and pixels.numel() > 0
        contexts[key] = {"pixels": pixels, "features": None} if has_images else None
        try:
            yield
        finally:
            contexts[key] = previous

    def _normalize(self, pixels: Tensor) -> Tensor:
        dtype = self.projection[1].weight.dtype
        return pixels.to(dtype=dtype) / 127.5 - 1.0

    def encode(self, pixels: Tensor) -> Tensor:
        """``[N, tokens, hidden]`` from ``uint8 [N, 3, S, S]``."""
        if pixels.shape[-1] != self.image_size or pixels.shape[-2] != self.image_size:
            raise ValueError(
                f"Images arrived at {tuple(pixels.shape[-2:])}; this run's vision "
                f"encoder reads {self.image_size}x{self.image_size} (--image-size)."
            )
        return self.projection(self.encoder(self._normalize(pixels)))

    # ------------------------------------------------------------------
    # The forward
    # ------------------------------------------------------------------

    def forward(
        self,
        inputs: Tensor,
        token_ends: Tensor,
        token_block_ids: Optional[Tensor] = None,
        images: Optional[Tensor] = None,
        image_offsets: Optional[Tensor] = None,
        losses=None,
    ) -> Tensor:
        """``inputs`` with the visible images fused in.

        ``token_ends[b, l]`` is the index of the last input token position ``l``
        has read. ``images``/``image_offsets`` are the batch's per-row channels
        (``uint8 [B, K, 3, S, S]`` and ``long [B, K]``, -1 = empty); without
        them the active :meth:`conditioned` block supplies the images."""
        B, L = inputs.shape[:2]
        context = None if images is not None else _contexts().get(id(self))
        if images is None and context is None:
            return inputs

        if context is not None:
            memory, offsets = self._context_memory(context, B, inputs.device)
            token_block_ids = None  # one conversation: no packed documents
        else:
            memory, offsets = self._batch_memory(images, image_offsets, losses)
            if memory is None:
                return inputs

        visible = self._visibility(token_ends, token_block_ids, offsets)
        tokens = memory.size(1) // offsets.size(1)
        visible = visible.repeat_interleave(tokens, dim=-1)
        if not visible.any():
            return inputs
        return self.fusion(inputs, memory.to(inputs.dtype), visible)

    def _batch_memory(self, images, image_offsets, losses):
        valid = image_offsets >= 0
        if not valid.any():
            return None, image_offsets
        pixels = images[valid]
        features = self.encode(pixels)
        B, K = image_offsets.shape
        rows, slots = valid.nonzero(as_tuple=True)
        memory = features.new_zeros(B, K, *features.shape[1:])
        memory = memory.index_put((rows, slots), features)
        if self.training:
            self._images_seen = int(pixels.size(0))
            if (
                self.objective is not None
                and losses is not None
                and torch.is_grad_enabled()
            ):
                losses.add_loss(
                    "vision", self.objective(self.encoder, self._normalize(pixels))
                )
        return memory.flatten(1, 2), image_offsets

    def _context_memory(self, context, rows: int, device):
        features = context["features"]
        if features is None or features.device != device:
            pixels = context["pixels"].to(device)
            with torch.no_grad():
                features = self.encode(pixels)
            context["features"] = features
        K = features.size(0)
        memory = features.flatten(0, 1).unsqueeze(0).expand(rows, -1, -1)
        offsets = torch.zeros(rows, K, dtype=torch.long, device=device)
        return memory, offsets

    @staticmethod
    def _visibility(
        token_ends: Tensor, token_block_ids: Optional[Tensor], offsets: Tensor
    ) -> Tensor:
        """``[B, L, K]``: may position ``l`` read image ``k``?"""
        valid = offsets >= 0
        start = offsets.clamp(min=0)
        visible = valid[:, None, :] & (start[:, None, :] <= token_ends[:, :, None] + 1)
        if token_block_ids is not None:
            length = token_block_ids.size(1)
            inside = start < length
            image_block = token_block_ids.gather(1, start.clamp(max=length - 1))
            ends = token_ends.clamp(0, length - 1)
            own_block = token_block_ids.gather(1, ends)
            same = own_block[:, :, None] == image_block[:, None, :]
            visible = visible & same & inside[:, None, :]
        return visible

    # ------------------------------------------------------------------
    # Readings
    # ------------------------------------------------------------------

    def training_metrics(self) -> dict:
        out = {}
        for part in (self.fusion, self.objective):
            metrics = getattr(part, "training_metrics", None)
            if metrics is not None:
                out.update(metrics())
        if self._images_seen is not None:
            out["vision_images"] = float(self._images_seen)
        out.update(self.probe_metrics)
        return out


def vision_image_size(model) -> Optional[int]:
    """The image side a model's vision module reads, or None without one."""
    core = getattr(model, "_orig_mod", model)
    vision = getattr(core, "vision", None)
    return getattr(vision, "image_size", None) if vision is not None else None
