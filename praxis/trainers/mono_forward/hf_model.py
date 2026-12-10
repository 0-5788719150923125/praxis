"""A ``PreTrainedModel`` face for Mono-Forward inference.

Mono-Forward trains each layer against its own projection ``M_i`` and never
trains the model's classifier on the trunk, so the model's own forward is not
what it learned. This face runs the route Mono-Forward trains and projects
through the last visited layer's ``M_i``; ``model.generate`` drives it, so
decoding gets the same logits processors, stop strings, deadline and streamer
as every other run.

No KV cache: every forward re-runs the whole prefix, so
``prepare_inputs_for_generation`` hands back the full sequence.
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from praxis import PraxisConfig
from praxis.utils import create_block_ids

__all__ = ["MonoForwardLM", "inference_model"]


class MonoForwardLM(PreTrainedModel, GenerationMixin):
    """Runs the Mono-Forward route over a model that has ``layer_projections``."""

    config_class = PraxisConfig
    main_input_name = "input_ids"
    supports_gradient_checkpointing = False
    _supports_sdpa = False
    _supports_flash_attn = False

    def __init__(self, model: Any) -> None:
        super().__init__(model.config)
        # Not a submodule: the face owns no weights, and a state_dict of it
        # would otherwise copy the model's.
        object.__setattr__(self, "_model", model)

    @property
    def device(self) -> torch.device:
        return next(self._model.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self._model.parameters()).dtype

    def can_generate(self) -> bool:
        return True

    def get_input_embeddings(self):
        return getattr(self._model, "embeds", None)

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        """Always the full prefix: there is no cache to trim it against."""
        return {"input_ids": input_ids, "use_cache": False}

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        """Embed (or encode), walk the route, project through the last ``M_i``.

        An encoder yields patch states, so the logits predict the first byte of
        the next patch. A halting strategy may end the route early.
        """
        model = self._model
        ids = input_ids.long().to(self.device)
        block_ids = create_block_ids(ids, model.config.eos_token_id)
        encoder = model.encoder if getattr(model, "encoder", False) else None
        if encoder is not None:
            hidden, _, _, patch_block_ids, _, _ = encoder.encode(ids, block_ids=block_ids)
            if patch_block_ids is not None:
                block_ids = patch_block_ids
        else:
            hidden = model.embeds(ids)

        halting = getattr(model.decoder, "halting", None)
        if halting is not None:
            halting.seed(hidden)
        layers = model.decoder.locals
        route = [i % len(layers) for i in range(model.config.depth)]
        visited = []
        for step, index in enumerate(route):
            hidden, *_ = layers[index](
                hidden,
                attention_mask=None,
                past_key_values=None,
                current_state=None,
                current_depth=step,
                block_ids=block_ids,
            )
            visited.append(index)
            if halting is not None and halting.check(hidden, step):
                break
        if getattr(model.config, "debug", False) and ids.size(0) == 1:
            print(f"DEBUG: inferencing through:  {' -> '.join(map(str, visited))}")
        logits = model.layer_projections[visited[-1]](hidden)
        return CausalLMOutputWithPast(logits=logits.to(input_ids.device))


def inference_model(trainer_type: str, model: Any) -> Any:
    """The model to decode and evaluate with: the face under Mono-Forward."""
    if trainer_type == "mono_forward":
        return MonoForwardLM(model)
    return model
