"""Mono-Forward as a training module for the shared training loop.

Each ``LocalLayer`` trains against its own projection matrix ``M_i``
(arXiv:2501.09238, section 3.1) on the same next-token objective as the
backprop path. A layer's input is detached, so no gradient crosses a layer
boundary; each visit's local loss is backpropagated as soon as it is computed,
which keeps activation memory constant in depth. The loop then steps one
optimizer over every layer and projection, so a layer visited several times
(recurrent depth) adds every visit's gradient to a single update.
"""

from __future__ import annotations

import time
from typing import Any, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from praxis.losses.layer_wise import compute_layer_wise_loss
from praxis.metrics import compute_softmax_collapse
from praxis.trainers.backpropagation import BackpropagationTrainer
from praxis.trainers.mono_forward.projection import ProjectionMatrix
from praxis.utils import create_block_ids

# Routers that pick layers per token; Mono-Forward walks a fixed route instead.
_ROUTED = {"smear", "distance", "prismatic", "scatter"}


def _encoder(model) -> Optional[nn.Module]:
    return model.encoder if getattr(model, "encoder", False) else None


def _projection_vocab_size(model) -> int:
    """The vocabulary ``M_i`` predicts in: whatever the input adapter consumes.

    An encoder reads its local byte vocabulary, so a projection sized for the
    external vocab could emit ids the encoder cannot read back during decoding.
    """
    byte_config = getattr(_encoder(model), "byte_config", None)
    size = getattr(byte_config, "local_vocab_size", None)
    return int(size) if size is not None else int(model.config.vocab_size)


def check_model(model) -> None:
    """Raise when the model has a shape Mono-Forward cannot train."""
    config = model.config
    if not hasattr(getattr(model, "decoder", None), "locals"):
        raise RuntimeError(
            "mono_forward needs model.decoder.locals, a ModuleList of LocalLayers."
        )
    if config.depth < config.num_layers:
        raise RuntimeError(
            "mono_forward requires depth >= num_layers "
            f"(got depth={config.depth}, num_layers={config.num_layers})."
        )
    if config.router_type in _ROUTED:
        raise RuntimeError(
            f"mono_forward does not support router_type={config.router_type!r}: "
            "it walks a fixed route through the layers, and these routers choose "
            "layers per token."
        )
    if getattr(config, "rl_type", None):
        raise RuntimeError(
            f"mono_forward does not support rl_type={config.rl_type!r}: RL rollouts "
            "call the model's own generate(), whose classifier Mono-Forward does "
            "not train."
        )
    if getattr(model, "embeds", None) is None and _encoder(model) is None:
        raise RuntimeError("mono_forward needs model.embeds or model.encoder.")


def attach_layer_projections(model) -> None:
    """Give every LocalLayer its own projection ``M_i``, as ``model.layer_projections``.

    Called before the optimizer is built, so the projections train, count and
    checkpoint like any other weight.
    """
    check_model(model)
    hidden = int(model.config.hidden_size)
    vocab = _projection_vocab_size(model)
    model.layer_projections = nn.ModuleList(
        ProjectionMatrix(hidden, vocab) for _ in model.decoder.locals
    )


def _patch_level_labels(input_ids: torch.Tensor, patch_lengths: torch.Tensor):
    """Next-patch labels for patch-level hidden states: the first byte of each
    patch, shifted by one. A lossy summary that only shapes the layers; decoding
    still goes through ``encoder.decode``."""
    seq_len = input_ids.shape[1]
    ends = patch_lengths.cumsum(dim=1)
    starts = torch.cat([torch.zeros_like(patch_lengths[:, :1]), ends[:, :-1]], dim=1)
    # Encoders may pad past seq_len; never gather beyond input_ids.
    starts = starts.clamp_max(seq_len - 1)
    return torch.gather(input_ids, 1, starts)[:, 1:].contiguous()


class MonoForwardTrainer(BackpropagationTrainer):
    """The training module for Mono-Forward; see the module docstring."""

    # The step backpropagates each local loss itself, through Trainer.backward.
    backward_in_step = True

    def __init__(self, model, *args, **kwargs):
        if not hasattr(model, "layer_projections"):
            attach_layer_projections(model)
        super().__init__(model, *args, **kwargs)
        self.num_layers = len(model.decoder.locals)
        self.route = [i % self.num_layers for i in range(model.config.depth)]

    def _compile(self, model, hparams):
        # Layers are called one at a time, never through the model's forward.
        return model

    # ── inputs ─────────────────────────────────────────────────────────────

    def _inputs(self, input_ids: torch.Tensor, train: bool):
        """``(hidden, labels, block_ids, aux_loss, decode_aux)`` for layer 0.

        The embedding is not trained, as in the reference. An encoder is: layer
        0's loss flows back into it while training.
        """
        model = self.model
        encoder = _encoder(model)
        token_block_ids = create_block_ids(input_ids, model.config.eos_token_id)
        if encoder is None:
            with torch.no_grad():
                hidden = model.embeds(input_ids)
            labels = input_ids[..., 1:].contiguous()
            return hidden, labels, token_block_ids, None, None
        with torch.set_grad_enabled(train):
            hidden, h_encoder, patch_lengths, block_ids, aux_loss, local_tokens = (
                encoder.encode(input_ids, block_ids=token_block_ids)
            )
        if not (torch.is_tensor(aux_loss) and aux_loss.requires_grad):
            aux_loss = None
        decode_aux = dict(
            h_encoder=h_encoder,
            patch_lengths=patch_lengths,
            local_decoder_tokens=local_tokens,
            token_block_ids=token_block_ids,
        )
        labels = _patch_level_labels(input_ids, patch_lengths)
        return hidden, labels, block_ids, aux_loss, decode_aux

    def _visit(self, step: int, hidden, labels, block_ids, input_ids, aux=None):
        """One layer visit: ``(hidden_out, local_loss)``."""
        index = self.route[step]
        hidden_out, _kv, _state, aux_loss, _exit = self.model.decoder.locals[index](
            hidden,
            attention_mask=None,
            past_key_values=None,
            current_state=None,
            current_depth=step,
            block_ids=block_ids,
        )
        aux_losses = [a for a in (aux_loss, aux) if a is not None]
        loss = compute_layer_wise_loss(
            hidden_states=hidden_out,
            labels=labels,
            classifier=self.model.layer_projections[index],
            criterion=self.model.criterion.main,
            strategy=getattr(self.model, "strategy", None),
            aux_losses=aux_losses or None,
            input_ids=input_ids,
        )
        return hidden_out, loss

    # ── training ───────────────────────────────────────────────────────────

    def training_step(self, batch, batch_idx):
        started = time.monotonic()
        fields, skip = self._handle_batch_format(batch, batch_idx, is_training=True)
        if skip:
            return None
        input_ids = fields["input_ids"]
        hidden, labels, block_ids, aux, decode_aux = self._inputs(input_ids, train=True)

        halting = getattr(self.model.decoder, "halting", None)
        depth = halting.get_depth() if halting is not None else len(self.route)
        layer_losses: List[float] = []
        for step in range(depth):
            if not hidden.requires_grad:
                hidden = hidden.detach().requires_grad_(True)
            hidden, loss = self._visit(
                step, hidden, labels, block_ids, input_ids, aux if step == 0 else None
            )
            self.trainer.backward(loss)
            layer_losses.append(float(loss.detach()))
            if step + 1 == depth:
                with torch.no_grad():
                    collapse = compute_softmax_collapse(
                        self.model.layer_projections[self.route[step]](hidden)
                    )
            hidden = hidden.detach()

        metrics = {}
        if decode_aux is not None:
            metrics["decode_loss"] = self._decode_step(hidden, input_ids, decode_aux)

        batch_size, length = input_ids.shape
        world = getattr(self.trainer, "world_size", 1) or 1
        self.num_tokens += batch_size * length * world
        self.train_step_ema = self._update_ema(
            self.train_step_ema, started - self.last_train_step_time
        )
        self.last_train_step_time = started

        loss = sum(layer_losses) / len(layer_losses)
        metrics.update(
            {
                "loss": loss,
                "batch": int(batch_idx),
                "learning_rate": self.scheduler.get_last_lr()[0],
                "num_tokens": self.num_tokens / 1_000_000_000,
                "avg_step_time": self.train_step_ema,
                "softmax_collapse": collapse,
            }
        )
        for step, value in enumerate(layer_losses):
            metrics[f"layer_{step}_loss"] = value
        self.log_dict(metrics, on_step=True, logger=True, batch_size=batch_size)
        return torch.tensor(loss, device=input_ids.device)

    def _decode_step(self, hidden, input_ids, decode_aux) -> float:
        """Train the encoder's byte decoder and the classifier on the last layer's
        output, which the layer-wise losses never reach. Inputs are detached, so
        this updates those two alone."""
        _, features = self.model.encoder.decode(
            hidden.detach(),
            decode_aux["h_encoder"].detach(),
            input_ids,
            decode_aux["patch_lengths"],
            decode_aux["local_decoder_tokens"],
            block_ids=decode_aux["token_block_ids"],
        )
        logits = self.model.classifier(features)[..., :-1, :]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), input_ids[..., 1:].reshape(-1)
        )
        self.trainer.backward(loss)
        return float(loss.detach())

    # ── validation ─────────────────────────────────────────────────────────

    def validation_step(self, batch, batch_idx):
        fields, skip = self._handle_batch_format(batch, batch_idx, is_training=False)
        if skip:
            return None
        input_ids = fields["input_ids"]
        hidden, labels, block_ids, _aux, _dec = self._inputs(input_ids, train=False)
        self.val_scored_batches += 1
        for step in range(len(self.route)):
            hidden, loss = self._visit(step, hidden, labels, block_ids, input_ids)
        stats = {"val_loss": loss}
        if not self.byte_level:
            stats["val_perplexity"] = torch.exp(loss.float())
        self.log_dict(
            stats, on_step=False, on_epoch=True, logger=True, batch_size=len(input_ids)
        )
