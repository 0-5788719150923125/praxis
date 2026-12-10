"""Vision: images as conditioning for the language model, trained jointly.

A profile names three parts, each with its own contract so any can be swapped
alone: an encoder (pixels to one token per patch, ``praxis/vision/encoders.py``),
a fusion (image tokens into the sequence, ``fusion.py``) and an optional
objective (the encoder's own loss, ``objectives.py``). Images reach training
through datasets whose documents carry them (the ``vision`` collection) and
reach the chat through pasted images; ``praxis/vision/module.py`` describes
where in a sequence an image can be read.
"""

from functools import partial

from praxis import registry
from praxis.registry import Entry
from praxis.vision.encoders import ConvGrid, PatchTransformer
from praxis.vision.fusion import GatedCrossAttention
from praxis.vision.module import Vision, vision_image_size
from praxis.vision.objectives import MaskedPatchReconstruction


def no_vision(config) -> None:
    """Text only."""
    return None


registry.declare(
    "vision",
    title="Vision",
    doc=(
        "Image conditioning, selected with ``--vision-type``. Every part trains "
        "from scratch with the model: an encoder turns each image into one token "
        "per patch, a fusion lets the sequence read those tokens, and an optional "
        "objective gives the encoder a loss of its own. Sized by ``--image-size``, "
        "``--image-patch-size`` and ``--vision-depth``, at ``--hidden-size`` "
        "width. Train on a collection whose documents carry images (``vision``); "
        "the web chat takes pasted images."
    ),
    entries={
        "none": no_vision,
        "vit": Entry(
            partial(
                Vision,
                encoder=PatchTransformer,
                fusion=GatedCrossAttention,
                objective=MaskedPatchReconstruction,
            ),
            (
                "A small ViT, read through gated cross-attention on the decoder's "
                "input, with masked-patch reconstruction (60% hidden) as the "
                "encoder's own loss."
            ),
        ),
        "vit_text_only": Entry(
            partial(Vision, encoder=PatchTransformer, fusion=GatedCrossAttention),
            (
                "``vit`` without the reconstruction loss: the encoder learns only "
                "from the language loss, through the gate."
            ),
        ),
        "conv": Entry(
            partial(
                Vision,
                encoder=ConvGrid,
                fusion=GatedCrossAttention,
                objective=MaskedPatchReconstruction,
            ),
            (
                "``vit`` with a strided convolution stack in place of the "
                "transformer: local features only."
            ),
        ),
    },
)

__all__ = [
    "ConvGrid",
    "GatedCrossAttention",
    "MaskedPatchReconstruction",
    "PatchTransformer",
    "Vision",
    "vision_image_size",
]
