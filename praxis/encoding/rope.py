import math
from typing import Optional, Tuple, TypeVar

import torch
import torch.nn.functional as F
from torch import nn

from praxis.encoding.nope import NoPE

ConfigType = TypeVar("ConfigType", bound="AutoConfig")

# Learned theta is bounded to this range via a sigmoid, so it can never
# explode or collapse. THETA_MIN sits in the 50-200 band Huang & Chen (IEEE
# Access 2025) found best. Theta starts at the standard 10000, the midpoint of
# the range in log space. The same study found 400-800 optimal at small scale
# on token positions. byte-latent-d's trunk counted byte offsets, several per
# word, and there theta ~700 left no band slow enough to match content a few
# hundred bytes back.
THETA_MIN: float = 100.0
THETA_MAX: float = 1_000_000.0
THETA_INIT: float = 10_000.0


class RoPE(NoPE):
    """
    An implementation of Rotary Position Embeddings (RoPE).
    Supports Grouped Query Attention and odd head dimensions.

    The base ``theta`` is learned rather than fixed at 10000, with a per-depth
    log-theta delta so each recurrent-depth pass gets its own positional zoom
    (coarse-to-fine across depths). Parameterized in a bounded log space:
    theta = THETA_MIN * (THETA_MAX/THETA_MIN)^sigmoid(z_base + z_delta[depth]).
    z_base inits theta to THETA_INIT; z_delta is zero-init so every depth
    starts there and specializes from data.
    """

    def __init__(self, config: ConfigType, *args, **kwargs):
        """
        Initialize Rotary Position Embeddings.

        Args:
            config: Model configuration object
            *args: Additional arguments
            **kwargs: Additional keyword arguments
        """
        super().__init__(config)
        self.depth = config.depth
        # Bounded log-theta: shared base + zero-init per-depth delta. z_base is
        # the sigmoid logit that lands theta on THETA_INIT.
        s = math.log(THETA_INIT / THETA_MIN) / math.log(THETA_MAX / THETA_MIN)
        z_init = math.log(s / (1.0 - s))
        self.log_theta_base = nn.Parameter(torch.full((1,), z_init))
        # Held as a flat [depth] vector, NOT nn.Embedding(depth, 1). Gradient
        # centralization (`use_gc`, on the composite's secondary optimizer)
        # subtracts a gradient's mean over every dim but the first, so for any
        # shape whose trailing dims are all 1 that mean IS the element and the
        # gradient is annihilated to exactly zero. As an Embedding this param
        # sat bit-exactly at its zero init for a whole run while
        # ``log_theta_base`` (1D, so GC skips it) trained normally.
        self.depth_log_theta = nn.Parameter(torch.zeros(self.depth))
        self._cached_cos: Optional[torch.Tensor] = None
        self._cached_sin: Optional[torch.Tensor] = None
        self._cached_seq_length: Optional[int] = None
        self._register_load_state_dict_pre_hook(self._migrate_depth_log_theta)

    @staticmethod
    def _migrate_depth_log_theta(state_dict, prefix, *args, **kwargs) -> None:
        """Fold pre-existing ``depth_log_theta.weight`` [depth, 1] into [depth].

        The param used to be an nn.Embedding. Checkpoints written before the
        shape change carry the old key, and every one of them holds exactly
        zeros there (gradient centralization annihilated it - the reason for
        the change), so this only keeps a resume from failing on a missing key.
        """
        old = prefix + "depth_log_theta.weight"
        if old in state_dict:
            state_dict[prefix + "depth_log_theta"] = state_dict.pop(old).reshape(-1)

    @property
    def theta(self) -> float:
        """Effective base theta (depth 0), for logging / inspection."""
        with torch.no_grad():
            return self._effective_theta(0).item()

    def _effective_theta(self, current_depth: int) -> torch.Tensor:
        """Bounded, learned theta for a given recurrent depth."""
        idx = int(current_depth) % self.depth
        z = self.log_theta_base + self.depth_log_theta[idx]
        # span**sigmoid(z) written as exp(sigmoid(z)*log(span)): a scalar-base
        # power's backward needs log(base), which inductor can't lower when
        # dynamic=True makes the scalar a symbolic float (NYI log symbolic float).
        log_span = math.log(THETA_MAX / THETA_MIN)
        return THETA_MIN * torch.exp(log_span * torch.sigmoid(z))

    def _compute_inv_freq(
        self, head_dim: int, device: torch.device, current_depth: int
    ) -> torch.Tensor:
        """Inverse frequencies for every RoPE band (subclasses may subset)."""
        theta = self._effective_theta(current_depth).to(device)
        exponent = 2 * torch.arange(0, head_dim // 2, device=device).float() / head_dim
        return 1.0 / (theta**exponent)

    def _position_freqs(
        self,
        positions: torch.Tensor,
        inv_freq: torch.Tensor,
        current_depth: int,
    ) -> torch.Tensor:
        """Rotation angle per (position, band): linear in position for RoPE.

        Seam for subclasses (ArcHoPE) that warp the phase. Returns a tensor
        of shape [batch, seq_len, num_bands].
        """
        return torch.einsum("bi,j->bij", positions.float(), inv_freq)

    def before_scores(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        offset: int = 0,
        block_ids: Optional[torch.Tensor] = None,
        current_depth: int = 0,
        positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply rotary position embeddings to queries and keys.

        Args:
            q: Query tensor of shape [batch_size, num_heads, seq_len, head_dim]
            k: Key tensor of shape [batch_size, num_heads, seq_len, head_dim]
            v: Value tensor of shape [batch_size, num_heads, seq_len, head_dim]
            offset: Position offset for continuous positions
            block_ids: Optional block IDs for segmented attention
            current_depth: Recurrent depth pass, selects the per-depth theta
            positions: Explicit ``[T]`` or ``[B, T]`` positions; override
                ``offset`` and ``block_ids``

        Returns:
            Tuple of (rotated_queries, rotated_keys, values)
        """
        q_seq_len = q.size(2)
        k_seq_len = k.size(2)
        device = q.device
        dtype = q.dtype
        head_dim = q.size(-1)

        # Compute embeddings using the longer sequence length
        max_seq_len = max(q_seq_len, k_seq_len)
        self._compute_rope_embeddings(
            head_dim,
            max_seq_len,
            device,
            dtype,
            offset,
            block_ids,
            current_depth,
            positions=positions,
        )

        # Under a KV cache the queries are the newest tokens: the last
        # `q_seq_len` of the `k_seq_len` positions.
        if q_seq_len < k_seq_len:
            q_cos = self._cached_cos[:, :, k_seq_len - q_seq_len : k_seq_len, :]
            q_sin = self._cached_sin[:, :, k_seq_len - q_seq_len : k_seq_len, :]
        else:
            # During training: normal behavior
            q_cos = self._cached_cos[:, :, :q_seq_len, :]
            q_sin = self._cached_sin[:, :, :q_seq_len, :]

        k_cos = self._cached_cos[:, :, :k_seq_len, :]
        k_sin = self._cached_sin[:, :, :k_seq_len, :]

        # Apply rotations with different positional encodings
        q_rope = self._apply_rotary_pos_emb(q, q_cos, q_sin)
        k_rope = self._apply_rotary_pos_emb(k, k_cos, k_sin)

        return q_rope, k_rope, v

    def after_scores(
        self,
        scores: torch.Tensor,
        offset: int = 0,
        block_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Process attention scores (no-op in RoPE).

        Args:
            scores: Attention scores tensor of shape [batch_size, num_heads, seq_len, seq_len]
            offset: Position offset (unused in RoPE, for API compatibility)
            block_ids: Optional block IDs for segmented attention

        Returns:
            Unmodified attention scores
        """
        return scores

    def _compute_rope_embeddings(
        self,
        head_dim: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        offset: int = 0,
        block_ids: Optional[torch.Tensor] = None,
        current_depth: int = 0,
        positions: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Compute rotary positional embeddings for the given parameters.

        Args:
            head_dim: Dimension of each attention head
            seq_len: Maximum sequence length to compute embeddings for
            device: Device to create tensors on
            dtype: Data type for the embeddings
            offset: Position offset for continuous positions
            block_ids: Optional block IDs for segmented attention
            current_depth: Recurrent depth pass, selects the per-depth theta
        """
        # Recomputed each call: theta is learned, so inv_freq carries gradient.
        inv_freq = self._compute_inv_freq(head_dim, device, current_depth)

        if positions is not None:
            positions = positions.view(1, -1) if positions.dim() == 1 else positions
        elif block_ids is not None and block_ids.size(1) != 1:
            positions = self._compute_relative_positions_vectorized(
                block_ids, device
            )  # Shape: [batch_size, seq_len]
        else:
            positions = (torch.arange(seq_len, device=device) + offset).unsqueeze(0)

        freqs = self._position_freqs(positions, inv_freq, current_depth)

        cos = torch.cos(freqs)  # [batch_size, seq_len, bands]
        sin = torch.sin(freqs)  # [batch_size, seq_len, bands]

        # Rotate-half layout, as in transformers' Llama: _apply_rotary_pos_emb
        # pairs x[..., j] with x[..., j + ceil(d/2)], and pair j turns at band
        # j, so the cache holds the bands in order. (An interleaved cache here
        # gave pairs 2i and 2i+1 the same band with opposite signs, so only the
        # faster half of the spectrum was used.) An odd head_dim leaves one
        # slot unpaired: cos 1, sin 0, so it passes through unrotated.
        unpaired = (head_dim + 1) // 2 - cos.size(-1)
        if unpaired > 0:
            cos = F.pad(cos, (0, unpaired), value=1.0)
            sin = F.pad(sin, (0, unpaired), value=0.0)
        cos = cos.unsqueeze(1)  # [batch_size, 1, seq_len, ceil(head_dim/2)]
        sin = sin.unsqueeze(1)

        self._cached_cos = cos.to(dtype)
        self._cached_sin = sin.to(dtype)
        self._cached_seq_length = seq_len

    def _compute_relative_positions_vectorized(
        self, block_ids: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """Positions that restart at each block boundary. See :func:`segment_positions`."""
        return segment_positions(block_ids)

    def _apply_rotary_pos_emb(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply rotary position embeddings with proper handling of odd dimensions.

        Args:
            x: Input tensor to apply rotations to
            cos: Cosine part of the rotation
            sin: Sine part of the rotation

        Returns:
            Tensor with rotary positional embeddings applied
        """
        seq_len = x.size(2)

        # Ensure proper broadcasting
        cos = cos[:, :, :seq_len, :]
        sin = sin[:, :, :seq_len, :]

        # Rotate-half pairs: x1[j] with x2[j] (handles odd dimensions)
        x1, x2 = x.chunk(2, dim=-1)
        d1, d2 = x1.size(-1), x2.size(-1)

        # Pad x2 if head_dim is odd
        if d1 > d2:
            x2 = F.pad(x2, (0, 1))  # Pad last dimension with zero

        # Apply rotations using d1 consistently
        out1 = x1 * cos[..., :d1] - x2 * sin[..., :d1]
        out2 = x1 * sin[..., :d1] + x2 * cos[..., :d1]

        # Truncate out2 if head_dim is odd
        if d1 > d2:
            out2 = out2[..., :d2]

        return torch.cat([out1, out2], dim=-1)


def segment_positions(block_ids: torch.Tensor) -> torch.Tensor:
    """
    Compute relative positions respecting block boundaries.

    Args:
        block_ids: Block IDs tensor of shape [batch_size, seq_len]

    Returns:
        Tensor of positions respecting block boundaries
    """
    # Create mask for valid tokens
    mask = block_ids != -1

    # Create position indices
    positions = torch.cumsum(mask, dim=-1)

    # Create segment boundaries
    boundaries = torch.nn.functional.pad(
        block_ids[:, 1:] != block_ids[:, :-1], (1, 0), value=True
    )

    # Reset cumsum at boundaries
    restarted = (
        positions
        - positions.masked_fill(~mask, 0).masked_fill(~boundaries, 0).cummax(dim=-1)[0]
    )

    # Zero out special token positions
    return restarted * mask
