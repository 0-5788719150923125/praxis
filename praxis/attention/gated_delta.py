"""Gated DeltaNet: a token mixer whose memory is a matrix the sequence writes into.

Each head keeps a state ``S`` (key width x value width). Per token it fades ``S``
by a learned decay, erases what ``S`` recalls for the key, and writes the value
there; the output is what ``S`` recalls for the query:

    S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t k_t v_t^T,    o_t = S_t^T q_t

Yang, Kautz and Hatamizadeh, *Gated Delta Networks* (arXiv:2412.06464). The layer
around the rule follows AllenAI's olmicro (``OlmicroGatedDeltaNet``): q, k and v
through a kernel-4 causal convolution and SiLU, q and k L2-normalized, the decay
parameterized as in Mamba-2 (``-exp(A_log) * softplus(a + dt_bias)``), beta a
doubled sigmoid so a write can overshoot (negative eigenvalues, as in *Unlocking
State-Tracking in Linear RNNs Through Negative Eigenvalues*), values twice as wide
as keys, and the output through an RMSNorm gated by SiLU of its own projection.

Training runs the chunked form (``chunk_gated_delta``), exact against the
token-by-token ``recurrent_gated_delta``. Packed documents never share a state:
the decay is forced to ~0 at each document's first token, and the convolution
never reads across a document boundary.

Generation caches the state and the convolution's last inputs per depth slot,
so each new token costs the same whatever the context length. Cached tokens
continue the cached document: a boundary is seen only inside what a forward is
handed. The hybrid caches only once self-attention does (next/generation_cache.md).
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from praxis.attention.cache import PraxisCache
from praxis.attention.self_attention import SelfAttention

CHUNK_SIZE = 64
CONV_SIZE = 4
VALUE_EXPANSION = 2
NORM_EPS = 1e-5
# Log decay at a document's first token: exp(-30) ~ 1e-13 of the old state
# survives, and every exponent the chunked form takes stays a small difference.
RESET_DECAY = -30.0
# Hybrid placement: one self-attention layer per this many, the last always
# among them (olmicro's 4:1).
ATTENTION_EVERY = 5

_GROUP = {"group": "gated_delta", "group_order": 45}


def _l2norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def chunk_gated_delta(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    chunk_size: int = CHUNK_SIZE,
) -> Tuple[Tensor, Tensor]:
    """The gated delta rule over a whole sequence, a chunk at a time.

    ``q``, ``k`` ``[B, T, H, Dk]`` (normalized and scaled by the caller), ``v``
    ``[B, T, H, Dv]``, ``g`` ``[B, T, H]`` log decay (<= 0), ``beta``
    ``[B, T, H]``. Returns the outputs ``[B, T, H, Dv]`` and the final state
    ``[B, H, Dk, Dv]``. Within a chunk the delta rule's corrections are the WY
    representation, ``(I + A)^-1`` by one triangular solve; every exponent taken
    is a difference of cumulative decays, so none can overflow.
    """
    dtype = v.dtype
    with torch.autocast(device_type=v.device.type, enabled=False):
        q, k, v, g, beta = (x.transpose(1, 2).float() for x in (q, k, v, g, beta))
        batch, heads, length, key_width = k.shape
        value_width = v.shape[-1]
        pad = (-length) % chunk_size
        if pad:
            q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
            g, beta = (F.pad(x, (0, pad)) for x in (g, beta))
        chunks = (length + pad) // chunk_size
        q, k, v = (x.reshape(batch, heads, chunks, chunk_size, -1) for x in (q, k, v))
        g = g.reshape(batch, heads, chunks, chunk_size).cumsum(-1)
        beta = beta.reshape(batch, heads, chunks, chunk_size, 1)

        causal = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=v.device)
        causal = causal.tril()
        decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).masked_fill(~causal, -math.inf)
        decay = decay.exp()  # [B, H, N, C, C], zero above the diagonal

        k_beta = k * beta
        below = causal.tril(-1)
        strict = (k_beta @ k.transpose(-1, -2) * decay).masked_fill(~below, 0.0)
        eye = torch.eye(chunk_size, dtype=v.dtype, device=v.device)
        wy = torch.linalg.solve_triangular(
            eye + strict, eye.expand_as(strict), upper=False, unitriangular=True
        )
        values = wy @ (v * beta)
        keys = wy @ (k_beta * g.exp().unsqueeze(-1))

        state = v.new_zeros(batch, heads, key_width, value_width)
        outputs = []
        for i in range(chunks):
            q_i, k_i, g_i = q[:, :, i], k[:, :, i], g[:, :, i]
            fresh = values[:, :, i] - keys[:, :, i] @ state
            outputs.append(
                (q_i * g_i.exp().unsqueeze(-1)) @ state
                + (q_i @ k_i.transpose(-1, -2) * decay[:, :, i]) @ fresh
            )
            fade = (g_i[..., -1:] - g_i).exp().unsqueeze(-1)
            state = state * g_i[..., -1, None, None].exp()
            state = state + (k_i * fade).transpose(-1, -2) @ fresh

        out = torch.stack(outputs, dim=2).reshape(batch, heads, -1, value_width)
        out = out[:, :, :length].transpose(1, 2)
    return out.to(dtype), state


def recurrent_gated_delta(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    state: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor]:
    """The same rule one token at a time (shapes as ``chunk_gated_delta``):
    the reference the chunked form is held to, and the decode step."""
    dtype = v.dtype
    q, k, v, g, beta = (x.float() for x in (q, k, v, g, beta))
    batch, length, heads, key_width = k.shape
    if state is None:
        state = v.new_zeros(batch, heads, key_width, v.shape[-1])
    state = state.float()
    outputs = []
    for t in range(length):
        state = state * g[:, t, :, None, None].exp()
        recalled = torch.einsum("bhk,bhkv->bhv", k[:, t], state)
        written = (v[:, t] - recalled) * beta[:, t, :, None]
        state = state + torch.einsum("bhk,bhv->bhkv", k[:, t], written)
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], state))
    return torch.stack(outputs, dim=1).to(dtype), state


class ShortConvolution(nn.Module):
    """Depthwise causal convolution with SiLU that never reads across a document
    boundary. ``weight[:, j]`` multiplies the input ``j`` steps back."""

    def __init__(self, channels: int, kernel: int = CONV_SIZE) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, kernel))
        bound = 1.0 / math.sqrt(kernel)  # nn.Conv1d's default for a depthwise kernel
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x: Tensor, same_document: Optional[list] = None) -> Tensor:
        length = x.size(1)
        out = x * self.weight[:, 0]
        for j in range(1, self.weight.size(1)):
            shifted = F.pad(x, (0, 0, j, 0))[:, :length]
            if same_document is not None:
                shifted = shifted * same_document[j - 1].unsqueeze(-1)
            out = out + shifted * self.weight[:, j]
        return F.silu(out)


class GatedDeltaNet(nn.Module):
    """Gated DeltaNet as an attention entry: ``num_heads`` heads, keys
    ``head_size`` wide (or ``hidden_size // num_heads``), values twice that.
    ``num_queries`` does not apply (queries and keys share heads)."""

    # The state carries forward along the sequence, so it cannot read backwards.
    supports_bidirectional = False
    supports_cache = True

    metric_descriptions = {
        "gated_delta_memory": {
            "description": (
                "Tokens until a write fades to 1/e (1 / mean decay rate per head, "
                "geometric mean over heads), learned decay only. Rising = the layer "
                "keeps what it writes for longer."
            ),
            "chart": {
                "title": "Delta Memory Length",
                "y_label": "tokens",
                "y_scale": "logarithmic",
                "order": 10,
                **_GROUP,
            },
        },
        "gated_delta_write": {
            "description": (
                "Mean write strength beta (0 to 2). 1 replaces what the state held "
                "for a key; below 1 blends; above 1 overshoots."
            ),
            "chart": {
                "title": "Delta Write Strength",
                "y_label": "beta",
                "order": 20,
                **_GROUP,
            },
        },
        "gated_delta_overshoot": {
            "description": (
                "Share of writes with beta above 1, where the state's eigenvalue "
                "along the key turns negative. Near 0 = the doubled range is unused."
            ),
            "chart": {
                "title": "Delta Overshoot Share",
                "y_label": "share of writes",
                "order": 30,
                **_GROUP,
            },
        },
    }
    per_layer_metrics = frozenset(metric_descriptions)

    def __init__(self, config, **kwargs) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.key_width = getattr(config, "head_size", None) or (
            hidden_size // self.num_heads
        )
        self.value_width = VALUE_EXPANSION * self.key_width
        self.key_dim = self.num_heads * self.key_width
        self.value_dim = self.num_heads * self.value_width

        self.qkv = nn.Linear(hidden_size, 2 * self.key_dim + self.value_dim, bias=False)
        self.conv = ShortConvolution(2 * self.key_dim + self.value_dim)
        # Per head: the decay's input (a) and the write strength's (b).
        self.decay_and_write = nn.Linear(hidden_size, 2 * self.num_heads, bias=False)
        self.output_gate = nn.Linear(hidden_size, self.value_dim, bias=False)
        self.norm_weight = nn.Parameter(torch.ones(self.value_width))
        self.output = nn.Linear(self.value_dim, hidden_size, bias=False)
        self.dropout = nn.Dropout(config.dropout)

        # Mamba-2's decay: A uniform on (0, 16], dt log-uniform on [1e-3, 0.1],
        # dt_bias the inverse softplus of dt (olmicro's initialization).
        rate = torch.empty(self.num_heads).uniform_(0, 16).clamp_(min=1e-4)
        self.A_log = nn.Parameter(rate.log())
        dt = torch.exp(
            torch.empty(self.num_heads).uniform_(math.log(1e-3), math.log(0.1))
        ).clamp_(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

        self._memory: Optional[Tensor] = None
        self._write: Optional[Tensor] = None
        self._overshoot: Optional[Tensor] = None

    def forward(
        self,
        inputs: Tensor,
        attention_mask: Optional[Tensor] = None,
        past_key_values: Optional[object] = None,
        block_ids: Optional[Tensor] = None,
        current_depth: int = 0,
    ) -> Tuple[Tensor, Optional[object], float]:
        """``attention_mask`` is ignored, as in SelfAttention; ``block_ids``
        ``[B, T]`` separates packed documents. A ``PraxisCache`` carries the
        state and the convolution's tail between generation steps."""
        batch, length, _ = inputs.shape
        heads = self.num_heads
        tail = CONV_SIZE - 1

        cache = past_key_values if isinstance(past_key_values, PraxisCache) else None
        cached = cache.get_state(current_depth) if cache is not None else None

        projected = self.qkv(inputs)
        documents = self._documents(block_ids, batch, length)
        if cached is not None:
            # The convolution reads the cached inputs before the new ones, which
            # continue their document.
            projected = torch.cat([cached["conv"], projected], dim=1)
            if documents is not None:
                documents = torch.cat(
                    [documents[:, :1].expand(-1, tail), documents], dim=1
                )

        same_document = None
        starts = None
        if documents is not None:
            span = documents.size(1)
            same_document = [
                documents == F.pad(documents, (j, 0), value=-1)[:, :span]
                for j in range(1, CONV_SIZE)
            ]
            starts = (~same_document[0])[:, -length:]

        mixed = self.conv(projected, same_document)[:, -length:]
        q, k, v = mixed.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = _l2norm(q.view(batch, length, heads, self.key_width)) * (
            self.key_width**-0.5
        )
        k = _l2norm(k.view(batch, length, heads, self.key_width))
        v = v.view(batch, length, heads, self.value_width)

        a, b = self.decay_and_write(inputs).float().chunk(2, dim=-1)
        g = -self.A_log.float().exp() * F.softplus(a + self.dt_bias.float())
        beta = 2.0 * torch.sigmoid(b)
        if self.training:
            self._record(g, beta)
        if starts is not None:
            g = g.masked_fill(starts.unsqueeze(-1), RESET_DECAY)

        if cached is None:
            out, state = chunk_gated_delta(q, k, v, g, beta)
        else:
            out, state = recurrent_gated_delta(q, k, v, g, beta, cached["state"])
        if cache is not None:
            cache.set_state(
                current_depth,
                {
                    "conv": F.pad(projected, (0, 0, tail, 0))[:, -tail:].detach(),
                    "state": state.detach(),
                    "pos": (cached["pos"] if cached is not None else 0) + length,
                },
            )

        gate = self.output_gate(inputs).view(batch, length, heads, self.value_width)
        out = out.float()
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + NORM_EPS)
        out = out * self.norm_weight.float() * F.silu(gate.float())
        out = out.to(inputs.dtype).reshape(batch, length, self.value_dim)
        return self.dropout(self.output(out)), past_key_values, 0.0

    @staticmethod
    def _documents(
        block_ids: Optional[Tensor], batch: int, length: int
    ) -> Optional[Tensor]:
        # Declined, as SelfAttention declines it, when it does not line up with
        # the positions this layer sees.
        if (
            block_ids is None
            or block_ids.dim() != 2
            or block_ids.size(0) != batch
            or block_ids.size(1) < length
        ):
            return None
        return block_ids[:, :length]

    @torch.no_grad()
    def _record(self, g: Tensor, beta: Tensor) -> None:
        rate = (-g).mean(dim=(0, 1)).clamp_min(1e-12)  # per head
        self._memory = (-rate.log()).mean().exp()
        self._write = beta.mean()
        self._overshoot = (beta > 1.0).float().mean()

    def training_metrics(self) -> dict:
        if self._memory is None:
            return {}
        return {
            "gated_delta_memory": self._memory.item(),
            "gated_delta_write": self._write.item(),
            "gated_delta_overshoot": self._overshoot.item(),
        }


def attention_layers(num_layers: int) -> frozenset:
    """Which layers of a hybrid stack are self-attention: one per
    ``ATTENTION_EVERY``, spread evenly and ending on the last layer. 20 layers
    gives olmicro's 4, 9, 14 and 19; 4 layers gives 3."""
    count = math.ceil(num_layers / ATTENTION_EVERY)
    return frozenset(
        num_layers - 1 - round(i * num_layers / count) for i in range(count)
    )


class GatedDeltaHybrid:
    """Builds Gated DeltaNet or self-attention for one layer of the stack, by
    ``attention_layers``. Needs the layer's index, so a block built outside the
    decoder's stack (a shared-block router, an expert manager, an MTP block) is
    refused."""

    supports_bidirectional = False
    places_by_layer = True
    # Its self-attention layers carry the ghost; the DeltaNet layers have no
    # softmax to give one to.
    ghostmax = True

    def __new__(cls, config, layer_index: Optional[int] = None, **kwargs):
        if layer_index is None:
            raise ValueError(
                f"--attention-type {config.attention_type!r} places its modules by "
                "layer index, and this block was built outside the decoder's layer "
                "stack (a shared-block router, an expert manager or an MTP block), "
                "which has no index to place by"
            )
        num_layers = getattr(config, "num_layers", None) or config.num_experts
        if layer_index in attention_layers(num_layers):
            return SelfAttention(config)
        return GatedDeltaNet(config)
