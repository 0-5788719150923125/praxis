import math
import os
from typing import List, Optional, Sequence, Tuple, TypeVar

os.environ["BLT_SUPPRESS_ATTN_ERROR"] = "1"
os.environ["BLT_ALLOW_MISSING_FLEX_ATTENTION"] = "1"

import torch
import torch.nn.functional as F
import torch.nn.utils.rnn as rnn_utils
from torch import nn

from ..base import BaseEncoder
from .config import ByteLatentConfig, create_base_config
from .constants import BOE_ID, EOS_ID
from .merge import PatchMerge
from .patcher import (
    Patcher,
    PatcherConfig,
    PatchingMode,
    calculate_entropies,
    concat_downsample,
    cross_attn_mask,
    decoder_patch_ids_from_lengths,
    get_blt_input,
    patch_ids_from_lengths,
    patch_reduce,
)

ConfigType = TypeVar("ConfigType", bound="AutoConfig")


class ByteLatentEncoder(BaseEncoder):
    """
    An implementation of the Byte Latent Encoder/Decoder, from:
    https://arxiv.org/abs/2412.09871

    TODO: This code is an absolute mess. Both this repo and BLT are in active development, so
    it has been difficult to standardize. This could be a lot cleaner.
    """

    # The byte/trunk merge's readings, published under the encoder because the
    # dashboard discovers encoder chart hints here (praxis/metrics/descriptions.py).
    metric_descriptions = dict(PatchMerge.metric_descriptions)

    def training_metrics(self) -> dict:
        merge = getattr(getattr(self, "decoder", None), "merge", None)
        return merge.training_metrics() if merge is not None else {}

    def __init__(
        self,
        config: ConfigType,
        *,
        # Patching configuration
        patching_mode: str = "space",
        patching_threshold: float = math.pi,
        patch_size: int = 6,
        target_compression_ratio: float = 0.125,
        # Encoder/decoder architecture
        local_architecture: str = "recurrent",
        n_layers_encoder: int = 3,
        n_layers_decoder: int = 3,
        local_window: int = 512,
        # Input embeddings (``embeddings`` profile key)
        embeddings: str = "byte_hash",
        # Entropy model (for entropy patching)
        entropy_model_layers: int = 2,
        # Cross attention (advanced)
        cross_attn_encoder: bool = False,
        cross_attn_decoder: bool = False,
        # How the local decoder combines the byte path and the trunk
        merge: str = "add",
        # Other options
        downsampling_method: str = "max",
    ) -> None:
        """
        Initialize byte latent encoder/decoder.

        Args:
            config: Configuration object with model parameters
            patching_mode: How to create patches ("space", "entropy", "static")
            patching_threshold: Threshold for entropy-based patching
            patch_size: Size of patches for static patching
            target_compression_ratio: Target compression ratio for entropy patching
            local_architecture: Architecture for local encoder/decoder ("recurrent", "conv")
            n_layers_encoder: Number of layers in local encoder
            n_layers_decoder: Number of layers in local decoder
            local_window: How many bytes back each transformer local layer
                attends (transformer architecture only)
            embeddings: ``embeddings`` profile key for the input embeddings
            entropy_model_layers: Number of layers in entropy model
            cross_attn_encoder: Enable cross-attention in encoder
            cross_attn_decoder: Enable cross-attention in decoder
            merge: How the local decoder combines the byte path with the trunk's
                patch output: "add" (BLT), "normalized" or "gated" (see merge.py)
            downsampling_method: Downsampling method ("max", "mean", "min", "topk:N")
        """
        super().__init__()
        self.debug: bool = getattr(config, "debug", False)
        self.log_rate: float = 0.005
        self.device_map = getattr(config, "device_map", "cpu")

        # Create byte config with explicit parameters
        self.byte_config = create_base_config(config)
        self.byte_config.dim_token_emb = config.embed_size
        self.byte_config.patching_mode = patching_mode
        self.byte_config.patching_threshold = patching_threshold
        self.byte_config.patch_size = patch_size
        self.byte_config.n_layers_local_encoder = n_layers_encoder
        self.byte_config.n_layers_local_decoder = n_layers_decoder
        self.byte_config.sliding_window_size = local_window
        self.byte_config.cross_attn_encoder = cross_attn_encoder
        if cross_attn_decoder:
            # The local decoders implement no cross-attention layers, so the flag
            # would drop the trunk's patch output entirely rather than attend to it.
            raise NotImplementedError(
                "cross_attn_decoder has no implementation in the local decoders; "
                "it would disconnect the trunk. Use merge='add' or 'gated'."
            )
        self.byte_config.cross_attn_decoder = cross_attn_decoder
        self.byte_config.merge = merge
        self.byte_config.downsampling_by_pooling = downsampling_method

        # Input embeddings: a profile key resolved against the ``embeddings`` registry.
        # The model builds the module (sized via the input_* properties below)
        # and injects it through set_embeddings().
        self.embedding_profile = embeddings

        # Setup entropy model for entropy-based patching
        self.entropy_model: Optional[nn.Module] = None
        if patching_mode == "entropy":
            self.byte_config.monotonicity = True
            if local_architecture == "conv":
                self.entropy_model = ConvEntropyModel(
                    self.byte_config.local_vocab_size,
                    config.hidden_size,
                    config.dropout,
                    n_layers=entropy_model_layers,
                )
            elif local_architecture == "transformer":
                self.entropy_model = TransformerEntropyModel(
                    self.byte_config.local_vocab_size,
                    config.hidden_size,
                    config.dropout,
                    n_layers=entropy_model_layers,
                )
            else:
                self.entropy_model = RecurrentEntropyModel(
                    self.byte_config.local_vocab_size,
                    config.hidden_size,
                    config.dropout,
                    n_layers=entropy_model_layers,
                )

            # Threshold optimization parameters
            self.loss_scale: float = 1.0
            self.target_ratio: float = target_compression_ratio
            self.register_buffer(
                "optimal_threshold",
                torch.tensor(patching_threshold, dtype=torch.float32),
            )

        # Setup patcher
        self.patcher: Patcher = Patcher(
            PatcherConfig(
                realtime_patching=False,
                device=self.device_map,
                patch_size=patch_size,
                patching_mode=PatchingMode(patching_mode),
                threshold=patching_threshold,
                monotonicity=getattr(self.byte_config, "monotonicity", False),
                byte_offset=self.byte_config.byte_offset,
            )
        )
        self.patcher.entropy_model = self.entropy_model

        # Input embeddings live in the standard registry; the model injects
        # them via set_embeddings() after construction.
        self.embeddings: Optional[nn.Module] = None

        # Setup token projection if needed
        self.token_proj: Optional[nn.Linear] = None
        if self.byte_config.dim_token_emb != config.hidden_size:
            self.token_proj = nn.Linear(
                self.byte_config.dim_token_emb,
                config.hidden_size,
                bias=False,
            )

        # Setup local encoder/decoder based on architecture
        # ByteLatent uses its local byte-level vocab (byte_config.local_vocab_size)
        # which covers 256 bytes + 4 named specials + 4 tool specials.
        if local_architecture == "conv":
            self.encoder = ConvEncoder(self.byte_config)
            self.decoder = ConvDecoder(self.byte_config)
        elif local_architecture == "recurrent":
            self.encoder = RecurrentEncoder(self.byte_config)
            self.decoder = RecurrentDecoder(self.byte_config)
        elif local_architecture == "transformer":
            self.encoder = TransformerEncoder(self.byte_config)
            self.decoder = TransformerDecoder(self.byte_config)
        else:
            raise ValueError(f"Unknown local_architecture: {local_architecture}")

        self.local_architecture = local_architecture

    @property
    def nb_boe(self) -> int:
        """Number of beginning-of-example tokens to prepend, by patching mode.

        BOE is not information - it exists so the first patch contains exactly
        one real byte, which is what makes the decoder's lag work out
        (``decoder_patch_ids_from_lengths`` asserts
        ``first_patch_length - nb_boe == 1``).

        Modes that can produce a length-1 first patch on their own need none:

        * ``space`` cuts on character class, and the patcher forces the opening
          cut, so its first patch is already 1.
        * ``static`` emits ``[1, P, P, ...]`` for the same reason (see
          ``Patcher._static_patching``).

        ``entropy`` still needs the prefix: its boundaries follow the entropy
        model, so a length-1 first patch is not guaranteed.
        """
        if self.byte_config.patching_mode in ("space", "static"):
            return 0
        return max(0, self.byte_config.patch_size - 1)

    def __repr__(self) -> str:
        """
        String representation of the encoder module.

        Returns:
            String representation
        """
        return (
            f"{self.__class__.__name__}("
            + f"architecture='{self.local_architecture}', "
            + f"patching='{self.byte_config.patching_mode}', "
            + f"n_encoders={len(self.encoder.layers)}, "
            + f"n_decoders={len(self.decoder.layers)}"
            + (
                f", window={self.byte_config.sliding_window_size})"
                if self.local_architecture == "transformer"
                else ")"
            )
        )

    @property
    def output_dim(self) -> int:
        """Feature dim the classifier classifies (the decoder's output features)."""
        return self.byte_config.dim_token_emb

    @property
    def output_vocab_size(self) -> int:
        """Vocab the classifier targets (local byte vocab, not the global vocab)."""
        return self.byte_config.local_vocab_size

    @property
    def input_dim(self) -> int:
        """Embedding dim the injected input embeddings must produce."""
        return self.byte_config.dim_token_emb

    @property
    def input_vocab_size(self) -> int:
        """Vocab the per-byte input table covers (local byte vocab)."""
        return self.byte_config.local_vocab_size

    def set_embeddings(self, module: nn.Module) -> None:
        """Receive the input embedding module built from the ``embeddings`` registry."""
        self.embeddings = module

    @property
    def outputs_are_aligned(self) -> bool:
        """
        ByteLatent outputs are NOT pre-aligned: the decoder at position t predicts
        byte[t+1], matching standard autoregressive LM convention. Labels must be
        shifted by 1 (i.e., labels = input_ids[..., 1:]).

        This is critical for convergence: the encoder embed at position t already
        contains byte[t], so if labels = input_ids (no shift), the model trivially
        copies the encoder output instead of learning the decompression task.
        """
        return False

    @property
    def sequence_length_multiplier(self) -> int:
        """
        Return the factor by which sequence length should be multiplied
        when using this encoder. For byte-level encoders, this is 8 to handle
        UTF-8 byte sequences (since each UTF-8 character can be up to 4 bytes,
        and we need some headroom for multi-byte sequences).
        """
        return 8

    def trunk_token_ends(self, patch_lengths: Optional[torch.Tensor]):
        """A patch has read every byte up to its last; the BOE prefix is not
        input. Patches never span documents (the patcher cuts at block ids)."""
        if patch_lengths is None:
            return None
        return patch_lengths.cumsum(dim=-1) - 1 - self.nb_boe

    def encode(
        self,
        input_ids: torch.Tensor,
        block_ids: Optional[torch.LongTensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        float,
        torch.Tensor,
    ]:
        """
        Encode input tokens into latent representation using BLT reference logic.

        Args:
            input_ids: Input token IDs of shape [batch_size, seq_len]
            block_ids: Optional EOS-aware block IDs for the byte-level local
                encoder so packed documents don't bleed across boundaries.

        Returns:
            Tuple containing:
                - Patch embeddings (for global transformer processing)
                - Encoder output hidden states (for decoder, token-level)
                - Patch lengths tensor
                - Block IDs (always None - boundaries are smeared by patching
                  and shouldn't gate the global decoder)
                - Auxiliary loss value
                - Local decoder tokens (for proper decode alignment)
        """
        bs, N = input_ids.shape
        aux_loss: float = 0

        # Extend block_ids to cover the BOE prefix the patcher prepends. BOE
        # bytes belong to the first sequence in their row.
        if block_ids is not None and self.nb_boe > 0:
            local_block_ids = torch.cat(
                [block_ids[:, :1].expand(-1, self.nb_boe), block_ids], dim=1
            )
        else:
            local_block_ids = block_ids

        # Create proper token streams following BLT reference. The middle
        # stream (BLT's "global tokens") is discarded: this encoder builds its
        # global representation by DOWNSAMPLING the local encoder's hidden
        # states, so there is no token-level global stream to consume.
        local_encoder_tokens, _, local_decoder_tokens = get_blt_input(
            tokens=input_ids,
            enforce_patch_size_multiple=False,
            nb_boe=self.nb_boe,
            patch_size=self.byte_config.patch_size,
            boe_id=BOE_ID,
        )

        # Patching on encoder tokens
        if self.entropy_model is None:
            # Space patching mode
            patch_lengths, scores = self.patcher.patch(
                local_encoder_tokens, include_next_token=True, block_ids=local_block_ids
            )
        else:
            # Entropy patching mode
            entropy_scores, entropy_preds = calculate_entropies(
                tokens=local_encoder_tokens,
                entropy_model=self.entropy_model,
                patching_batch_size=bs,
                device=self.device_map,
                enable_grad=True,
            )
            if self.training:
                # Find optimal threshold from raw entropies - matches BLT's
                # entropy-mode behavior (no special-token entropy hacking).
                safe_threshold = self._find_safe_threshold(
                    local_encoder_tokens, entropy_scores
                )
                patch_lengths, scores = self.patcher.patch(
                    local_encoder_tokens,
                    include_next_token=True,
                    threshold=safe_threshold,
                    entropies=entropy_scores,
                    block_ids=local_block_ids,
                )

                # Entropy training loss on raw predictions.
                batch_size, seq_len = local_encoder_tokens.shape
                _, total_size = entropy_preds.shape
                vocab_size = total_size // seq_len

                reshaped_preds = entropy_preds.view(batch_size, seq_len, vocab_size)
                flattened_preds = reshaped_preds[:, :-1].reshape(-1, vocab_size)
                flattened_targets = local_encoder_tokens[:, 1:].reshape(-1)

                aux_loss = (
                    F.cross_entropy(flattened_preds, flattened_targets)
                    * self.loss_scale
                )
            else:
                # During inference, use stored optimal threshold on raw entropies.
                patch_lengths, scores = self.patcher.patch(
                    local_encoder_tokens,
                    include_next_token=True,
                    threshold=self.optimal_threshold.float(),
                    entropies=entropy_scores,
                    block_ids=local_block_ids,
                )

        # Create patch IDs from encoder token length
        patch_ids = patch_ids_from_lengths(
            patch_lengths, local_encoder_tokens.shape[-1]
        )

        # Create cross attention mask if needed
        cross_attn_mask_enc = None
        if self.byte_config.cross_attn_encoder:
            cross_attn_mask_enc = cross_attn_mask(
                patch_ids,
                patch_lengths,
                local_encoder_tokens.shape[-1],
                patches_as_queries=True,
                cross_attn_k=self.byte_config.cross_attn_k,
                window=self.byte_config.cross_attn_window_encoder,
                block_mask=False,
            )

        # Input embeddings (base byte table + optional n-gram hash), computed
        # on the byte stream before patching.
        if self.embeddings is None:
            raise RuntimeError(
                "Input embeddings not set; the model injects them from "
                "the ``embeddings`` registry via set_embeddings()."
            )
        embeds = self.embeddings(local_encoder_tokens)

        # Local encoder
        (h_encoder, h_cross), _ = self.encoder(
            tokens=local_encoder_tokens,
            embeds=embeds,
            patch_embeds=None,
            cross_mask=cross_attn_mask_enc,
            num_patches=patch_lengths.shape[1],
            patch_ids=patch_ids,
            mask=None,
            block_ids=local_block_ids,
        )

        # Downsampling to create patch representations
        h = self._downsample(h_encoder, h_cross, bs, patch_lengths, patch_ids)

        # NOTE: BLT's reference builds a patch-level "global token" stream here
        # (BOE-filled, with EOS stamped into the patch each separator landed
        # in) and feeds it to the global model. This encoder does not: its
        # global input is `h`, the DOWNSAMPLED hidden states. The stream was
        # built and then never read - see `create_patch_block_ids` for the
        # patch-level document boundaries that stream was really carrying.

        # Project to global dimension if needed
        if self.token_proj is not None:
            h = self.token_proj(h)

        # Post-downsample hook (e.g. VQ bottleneck in subclasses)
        h, aux_loss = self._post_downsample(h, aux_loss)

        # Project the token-level document boundaries onto patches so the
        # global decoder is isolated the same way the local encoder is.
        patch_block_ids = (
            None
            if local_block_ids is None
            else patch_block_ids_from_token_blocks(
                local_block_ids, patch_ids, h.shape[1]
            )
        )
        return (
            h,
            h_encoder,
            patch_lengths,
            patch_block_ids,
            aux_loss,
            local_decoder_tokens,
        )

    def _downsample(self, h_encoder, h_cross, bs, patch_lengths, patch_ids):
        """Downsample byte-level representations to patch-level. Override for custom pooling."""
        if self.byte_config.cross_attn_encoder:
            return h_cross.view(bs, patch_lengths.shape[1], -1)
        return downsample(
            h_encoder,
            patch_lengths.shape[1],
            patch_lengths,
            patch_ids,
            downsampling_by_pooling=self.byte_config.downsampling_by_pooling,
            patch_size=self.byte_config.patch_size,
        )

    def _post_downsample(self, h, aux_loss):
        """Hook for post-downsample processing (e.g. VQ). Returns (h, aux_loss)."""
        return h, aux_loss

    def decode(
        self,
        h: torch.Tensor,
        h_encoder: torch.Tensor,
        input_ids: torch.Tensor,
        patch_lengths: torch.Tensor,
        local_decoder_tokens: torch.Tensor,
        block_ids: Optional[torch.LongTensor] = None,
    ) -> torch.Tensor:
        """
        Decode latent representation back to token space using BLT reference logic.

        Args:
            h: Hidden states from global transformer (patch representations)
            h_encoder: Encoder output hidden states (byte-level)
            input_ids: Original input token IDs
            patch_lengths: Lengths of patches
            local_decoder_tokens: Decoder token sequence from encode()
            block_ids: Optional EOS-aware block IDs at the byte level

        Returns:
            Decoded output tensor
        """
        N = input_ids.shape[-1]  # Original sequence length

        # Trim encoder embeddings to exclude BOE tokens (BLT reference logic)
        if self.nb_boe > 0:
            dec_embeds = h_encoder[:, self.nb_boe : self.nb_boe + N, :]
        else:
            dec_embeds = h_encoder

        # Generate decoder patch IDs for the decoder token sequence
        decoder_patch_ids = decoder_patch_ids_from_lengths(
            patch_lengths, self.nb_boe, local_decoder_tokens.shape[-1]
        )

        # Gather from full h — decoder_patch_ids are 0-indexed from
        # patch_lengths[:, 1:], so index 0 maps to global patch 0 (the
        # BOE/first-byte patch).  Removing h[:, 1:, :] here was an off-by-one
        # that leaked future context (every byte group received the *next*
        # patch instead of the current one).
        assert (
            torch.max(decoder_patch_ids) + 1 <= h.shape[1]
        ), f"{torch.max(decoder_patch_ids) + 1} > {h.shape[1]}"
        assert (
            decoder_patch_ids.shape[1] == dec_embeds.shape[1]
        ), f"{decoder_patch_ids.shape[1]} != {dec_embeds.shape[1]}"

        # Cross-attention decoder handling
        cross_mask = None
        if self.byte_config.cross_attn_decoder:
            # Use cross-attention between bytes and patches
            cross_mask = cross_attn_mask(
                decoder_patch_ids,
                patch_lengths[:, 1:],  # Use decoder patch lengths (first patch removed)
                N,
                patches_as_queries=False,
                cross_attn_k=self.byte_config.cross_attn_k,
                window=self.byte_config.cross_attn_window_decoder,
                block_mask=False,
            )
        else:
            # Gather patch embeddings for each byte position from full global output
            h_aligned = torch.gather(
                h,
                1,
                decoder_patch_ids.unsqueeze(-1).expand(-1, -1, h.shape[-1]),
            )
            assert (
                local_decoder_tokens.shape == h_aligned.shape[:-1]
            ), f"Shape mismatch: {local_decoder_tokens.shape} != {h_aligned.shape[:-1]}"
            if block_ids is not None:
                h_aligned = self._isolate_documents(
                    h_aligned, block_ids, patch_lengths, decoder_patch_ids
                )
            h = h_aligned

        # Local decoder forward pass. Returns features only; the classifier
        # owns classification, so there are no encoder-side logits.
        decoder_embeds = self.decoder(
            tokens=local_decoder_tokens,
            embeds=dec_embeds,
            patch_embeds=h,
            cross_mask=cross_mask,
            mask=None,
            block_ids=block_ids,
        )

        return None, decoder_embeds

    def _isolate_documents(
        self,
        h_aligned: torch.Tensor,
        block_ids: torch.Tensor,
        patch_lengths: torch.Tensor,
        decoder_patch_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Zero the trunk output a byte position receives from another document.

        A position reads the output of the patch before its target's patch, so
        the first patch of a document would be predicted from the last patch of
        the previous one - context the trunk's own attention mask keeps out.
        The position just before a document starts keeps its own document's
        output: its target is the next document's first byte either way.
        """
        last_byte = (
            torch.cumsum(patch_lengths, dim=1).gather(1, decoder_patch_ids)
            - 1
            - self.nb_boe
        )
        source = block_ids.gather(1, last_byte.clamp(0, block_ids.size(1) - 1))
        foreign = source != block_ids[:, : source.size(1)]
        return h_aligned.masked_fill(foreign.unsqueeze(-1), 0.0)

    def _find_safe_threshold(
        self, input_ids: torch.Tensor, entropy_scores: torch.Tensor
    ) -> float:
        """
        Find a safe threshold for entropy-based patching.

        Args:
            input_ids: Input token IDs
            entropy_scores: Entropy scores for tokens

        Returns:
            Safe threshold value

        Raises:
            ValueError: If a working threshold cannot be found
        """
        # Start with current threshold
        threshold = self.optimal_threshold.float()  # Avoid .item() for torch.compile
        target_len = int(input_ids.shape[1] * self.target_ratio)

        # First, find any working threshold by doubling until we succeed
        while True:
            patch_lengths, _ = self.patcher.patch(
                input_ids,
                include_next_token=False,
                threshold=threshold,
                entropies=entropy_scores,
            )

            if patch_lengths.shape[1] <= target_len:
                # Found a working threshold
                safe_threshold = threshold
                break

            # If still too long, double the threshold
            threshold *= 2.0

            # Safety check - if we've increased too much, something is wrong
            if threshold > 1000.0:  # Arbitrary large number
                raise ValueError("Could not find a working threshold")

        # Now we can do binary search to optimize it
        left = threshold / 4.0  # Go back a bit to find better threshold
        right = threshold

        for _ in range(10):  # Usually converges in < 10 steps
            mid = (left + right) / 2
            patch_lengths, _ = self.patcher.patch(
                input_ids,
                include_next_token=False,
                threshold=mid,
                entropies=entropy_scores,
            )

            current_len = patch_lengths.shape[1]
            if current_len > target_len:
                # Sequence too long, need higher threshold
                left = mid
            else:
                # Sequence acceptable, but might be able to go lower
                right = mid
                safe_threshold = mid  # Keep track of last working threshold

            if abs(right - left) < 1e-4:
                break

        return safe_threshold


def downsample(
    h: torch.Tensor,
    num_patches: int,
    patch_lengths: Optional[torch.Tensor] = None,
    patch_ids: Optional[torch.Tensor] = None,
    downsampling_by_pooling: Optional[str] = None,
    patch_size: int = 4,
) -> torch.Tensor:
    """
    Downsample hidden representations through pooling or concatenation.

    Two options are available:
        a. concatenating embeddings in the patch
            Note: with dynamic patching, patch the last patch_size tokens.
        b. pooling embeddings in the patch

    Args:
        h: Hidden states tensor of shape [batch_size, seq_len, dim]
        num_patches: Number of patches to create
        patch_lengths: Optional patch lengths tensor
        patch_ids: Optional patch IDs tensor
        downsampling_by_pooling: Pooling method to use (if any)
        patch_size: Size of patches for fixed-length patching

    Returns:
        Downsampled tensor
    """
    # input: h.shape = [batch_size, seq_len, dim]
    # input: pool h.shape = [batch_size, seq_len / patch_size, dim]
    # if we don't use the cross_attn, we pool so that we convert bytes rep to patch rep
    if downsampling_by_pooling is not None and len(downsampling_by_pooling) > 0:
        # By pooling
        max_num_patches = num_patches
        assert (
            patch_ids is not None
        ), "Patch IDs must be provided for pooling-based downsampling"
        h = pooling_downsample(h, max_num_patches, downsampling_by_pooling, patch_ids)
    else:
        # TODO: remove this condition
        # By concatenating (fixed lengths patching)
        assert (
            patch_lengths is not None
        ), "Patch lengths must be provided for concatenation-based downsampling"
        h = concat_downsample(h, patch_lengths, patch_size)
    return h


def pooling_downsample(
    h: torch.Tensor, max_num_patches: int, pooling_mode: str, patch_ids: torch.Tensor
) -> torch.Tensor:
    """
    Downsample hidden representations using various pooling methods.

    Args:
        h: Hidden states tensor of shape [batch_size, seq_len, dim]
        max_num_patches: Maximum number of patches
        pooling_mode: Pooling method to use ("avg", "min", "max", or "topk:N")
        patch_ids: Patch IDs tensor of shape [batch_size, seq_len]

    Returns:
        Pooled tensor of shape [batch_size, max_num_patches, dim*n_modes]
        where n_modes is the number of pooling methods used

    Raises:
        AssertionError: If no pooling method was applied
    """
    cat: List[torch.Tensor] = []
    if "avg" in pooling_mode:
        cat.append(patch_reduce(h, max_num_patches, "mean", patch_ids))
    if "min" in pooling_mode:
        cat.append(patch_reduce(h, max_num_patches, "amin", patch_ids))
    if "max" in pooling_mode:
        cat.append(patch_reduce(h, max_num_patches, "amax", patch_ids))
    if pooling_mode.startswith("topk:"):
        k = int(pooling_mode.split(":")[1])
        cat.append(topk_mean_pooling(h, max_num_patches, patch_ids, k))

    assert len(cat) > 0, f"No pooling method was applied for mode: {pooling_mode}"
    h = torch.cat(cat, dim=-1)
    return h


def topk_mean_pooling(
    h: torch.Tensor, max_num_patches: int, patch_ids: torch.Tensor, k: int
) -> torch.Tensor:
    """
    Calculate top-k mean pooling for each patch.

    The function groups input embeddings (h) into patches using patch_ids, selects
    the top k elements per patch (ignoring padded values), and returns their mean.
    It effectively summarizes each patch by averaging its most significant k embeddings.

    Args:
        h: Hidden states tensor of shape [batch_size, seq_len, dim]
        max_num_patches: Maximum number of patches
        patch_ids: Patch IDs tensor of shape [batch_size, seq_len]
        k: Number of top elements to select from each patch

    Returns:
        Pooled tensor of shape [batch_size, max_num_patches, dim]
    """
    bs, seq_len, emb_dim = h.shape
    device = h.device

    # Compute how many tokens fall into each patch.
    # one_hot: [bs, seq_len, max_num_patches], then sum along seq_len → [bs, max_num_patches]
    one_hot = F.one_hot(patch_ids, num_classes=max_num_patches).to(h.dtype)
    counts = one_hot.sum(dim=1)  # shape: [bs, max_num_patches]

    # Expand patch_ids so it can be used as an index for scatter_reduce.
    # We want to operate on h which is [bs, seq_len, emb_dim], so expand patch_ids to that shape.
    patch_ids_exp = patch_ids.unsqueeze(-1).expand(bs, seq_len, emb_dim)
    # Work on a clone of h so that we can mask out used tokens.
    h_work = h.clone()

    # We'll use NEG_INF as the value to mark masked-out tokens.
    NEG_INF = -1e9

    # We'll collect the k max values for each patch.
    collected = []
    for i in range(k):
        # Perform a scatter_reduce (max) to compute the current max for each patch and embedding.
        # We create a temporary tensor (current_max) of shape [bs, max_num_patches, emb_dim],
        # and scatter_reduce from h_work along the sequence dimension (dim=1) based on patch_ids_exp.
        current_max = torch.zeros(
            bs, max_num_patches, emb_dim, device=device, dtype=h.dtype
        )
        current_max = current_max.scatter_reduce(
            dim=1,
            index=patch_ids_exp,
            src=h_work,
            reduce="amax",
            include_self=False,
        )
        collected.append(current_max)

        # To mask out the positions that produced the current max, we broadcast current_max back
        # to token-level via gather. (For each token, pick the max of its corresponding patch.)
        current_max_expanded = current_max.gather(1, patch_ids_exp)
        # Create a mask for positions that equal the current max.
        mask = h_work == current_max_expanded
        # Mask out these positions in h_work so they won't be selected in subsequent iterations.
        h_work = h_work.masked_fill(mask, NEG_INF)

    # Stack the k rounds: shape [k, bs, max_num_patches, emb_dim]
    topk_vals = torch.stack(collected, dim=0)
    # Rearrange to shape [bs, max_num_patches, k, emb_dim]
    topk_vals = topk_vals.permute(1, 2, 0, 3)

    # Build an iteration index vector of shape [1, 1, k] to compare against counts.
    iter_range = torch.arange(k, device=device).view(1, 1, k)  # shape: [1, 1, k]
    # Expand counts to shape [bs, max_num_patches, 1]
    counts_exp = counts.unsqueeze(-1)
    valid_mask = iter_range < counts_exp  # shape: [bs, max_num_patches, k]
    # Convert mask to float so we can multiply.
    valid_mask = valid_mask.to(h.dtype)

    # Sum the valid top-k values and divide by the number of valid iterations.
    sum_valid = (topk_vals * valid_mask.unsqueeze(-1)).sum(
        dim=2
    )  # shape: [bs, max_num_patches, emb_dim]
    num_valid = valid_mask.sum(dim=2).clamp(min=1)  # shape: [bs, max_num_patches]
    pooled = sum_valid / num_valid.unsqueeze(-1)
    return pooled


def patch_entropies_for_special_tokens(
    input_ids: torch.LongTensor,
    entropy_scores: torch.Tensor,
    special_tokens: Sequence[int],
    high_entropy_value: float = 1e9,
) -> torch.Tensor:
    """
    Forces patch boundaries at special tokens by setting their entropy scores high.

    The entropy-mode counterpart of the space patcher's unconditional
    ``patch_end_mask |= tokens < OFFSET`` (``find_space_patch_start_ids``).
    Currently UNUSED: entropy mode deliberately patches raw entropies to match
    the BLT reference, which means a document separator can land mid-patch
    there while under space patching it always opens one. Kept because that is
    a live question for packed training, not because anything calls it.

    Args:
        input_ids: Token IDs of shape [batch_size, seq_len]
        entropy_scores: Original entropy values of shape [batch_size, seq_len]
        special_tokens: Ids to force a boundary at. No default: ``0`` is
            ``PAD_ID``/``BOE_ID``, not a separator the data contains.
        high_entropy_value: Value to assign at special token positions

    Returns:
        Modified entropy scores tensor of shape [batch_size, seq_len]
    """
    # Convert special_tokens to tensor for isin operation
    special_tokens_tensor = torch.tensor(
        special_tokens, device=input_ids.device, dtype=input_ids.dtype
    )

    # Create special token mask using isin
    token_mask = torch.isin(input_ids, special_tokens_tensor)

    # Apply high entropy value where special tokens exist
    modified_entropy_scores = torch.where(
        token_mask,
        torch.tensor(
            high_entropy_value,
            device=entropy_scores.device,
            dtype=entropy_scores.dtype,
        ),
        entropy_scores,
    )

    return modified_entropy_scores


def mask_entropy_preds_at_special_tokens(
    input_ids: torch.LongTensor,
    entropy_preds: torch.Tensor,
    special_tokens: Sequence[int],
) -> torch.Tensor:
    """
    Masks entropy predictions at special token positions by setting them to zero.
    This prevents the model from learning to predict across sequence boundaries.

    Also currently UNUSED: the entropy loss in ``encode`` trains on raw
    predictions over the whole packed stream, separators included.

    Args:
        input_ids: Token IDs of shape [batch_size, seq_len]
        entropy_preds: Original entropy predictions of shape [batch_size, seq_len * vocab_size]
        special_tokens: Ids to mask. No default, for the same reason as
            ``patch_entropies_for_special_tokens``.

    Returns:
        Masked entropy predictions tensor of shape [batch_size, seq_len * vocab_size]
    """
    # Get shapes
    batch_size, seq_len = input_ids.shape

    # Calculate vocab_size
    _, total_size = entropy_preds.shape
    vocab_size = total_size // seq_len

    # Create special token positions mask
    special_tokens_tensor = torch.tensor(
        special_tokens, device=input_ids.device, dtype=input_ids.dtype
    )
    special_token_mask = torch.isin(input_ids, special_tokens_tensor)

    # Expand the per-position mask to cover all vocab entries per position
    # special_token_mask: [batch_size, seq_len] -> [batch_size, seq_len, 1]
    # then expand to [batch_size, seq_len, vocab_size] and flatten
    full_mask = (
        special_token_mask.unsqueeze(-1)
        .expand(-1, -1, vocab_size)
        .reshape_as(entropy_preds)
    )

    # Apply the mask - set to zero where special tokens exist
    masked_entropy_preds = torch.where(
        full_mask, torch.zeros_like(entropy_preds), entropy_preds
    )

    # Return the masked tensor
    return masked_entropy_preds


def patch_block_ids_from_token_blocks(
    token_block_ids: torch.LongTensor,
    patch_ids: torch.LongTensor,
    num_patches: int,
) -> torch.LongTensor:
    """Lift token-level document ids onto patches.

    Patching compresses the sequence, so the global decoder needs its
    boundaries expressed in patches. Rather than re-detect them (which is what
    ``create_patch_block_ids`` does, and which needs a separator id to exist in
    the data), this projects the ids the packer already supplied.

    A patch that straddles a seam takes the LATER document's id (``amax``).
    Such a patch holds the new document's opening bytes, and the document that
    ended has no further patches that would need to read it - so attributing it
    forward loses nothing, while attributing it backward would hide a
    document's own first bytes from the rest of that document.

    Args:
        token_block_ids: Block ids per token, [batch_size, seq_len]. Must be
            aligned with ``patch_ids`` (i.e. already extended over any BOE
            prefix).
        patch_ids: Patch index per token, [batch_size, seq_len].
        num_patches: Width of the patch axis to produce.

    Returns:
        Block ids per patch, [batch_size, num_patches].
    """
    bs = token_block_ids.shape[0]
    out = token_block_ids.new_zeros((bs, num_patches))
    return out.scatter_reduce(
        1, patch_ids, token_block_ids, reduce="amax", include_self=False
    )


def create_patch_block_ids(
    input_ids: torch.LongTensor,
    patch_lengths: torch.LongTensor,
    patch_ids: torch.LongTensor,
    special_tokens: Sequence[int],
) -> torch.LongTensor:
    """
    Creates block IDs for patches, with boundaries after patches containing special tokens.
    Special token patches are part of the previous block.

    The patch-level counterpart of ``praxis.utils.create_block_ids``: same
    document-isolation contract, but indexed by patch rather than by token, so
    it can gate the GLOBAL decoder's attention the way the token-level ids gate
    the local encoder's.

    ``special_tokens`` has no default: pass the separator explicitly
    (``EOS_ID`` for the formats that write one; see
    ``ChatFormat.document_separator``).

    Args:
        input_ids: Token IDs of shape [batch_size, seq_len]
        patch_lengths: Length of each patch of shape [batch_size, num_patches]
        patch_ids: Mapping of tokens to patches of shape [batch_size, seq_len]
        special_tokens: Separator ids whose patch ENDS a block. Must be the
            ids the data actually contains at document ends.

    Returns:
        Block IDs tensor of shape [batch_size, num_patches]
    """
    batch_size, seq_len = input_ids.shape
    _, num_patches = patch_lengths.shape

    # Create special token mask using isin
    special_tokens_tensor = torch.tensor(
        special_tokens, device=input_ids.device, dtype=input_ids.dtype
    )
    special_token_mask = torch.isin(input_ids, special_tokens_tensor).float()

    # Initialize tensor for accumulating special tokens per patch
    patch_special_counts = torch.zeros(
        (batch_size, num_patches), device=input_ids.device, dtype=torch.float
    )

    # Add up special tokens for each patch
    patch_special_counts.scatter_add_(
        1,  # scatter along patch dimension
        patch_ids,  # mapping from tokens to patches
        special_token_mask,  # which tokens are special
    )

    # Convert counts to boolean - any non-zero count means patch has special token
    patch_has_special = patch_special_counts > 0

    # Create boundaries only AFTER patches with special tokens
    patch_boundaries = torch.cat(
        [
            torch.ones(
                (batch_size, 1), device=patch_has_special.device, dtype=torch.bool
            ),  # First patch always starts a block
            patch_has_special[
                :, :-1
            ],  # Only create boundary after special token patches
        ],
        dim=1,
    )

    # Generate block ids
    patch_block_ids = patch_boundaries.cumsum(dim=1)

    return patch_block_ids


@torch.compiler.disable
def packed_rnn_block(
    rnn: nn.Module,
    x: torch.Tensor,
    input_ids: torch.Tensor,
    eos_token_id: Optional[int] = None,
    block_ids: Optional[torch.LongTensor] = None,
) -> torch.Tensor:
    """Efficiently use packed sequences within transformer architecture.

    Runs EAGER, for the same reason ``Patcher.patch`` does: the block count and the
    longest block are properties of where the document separators landed, so
    ``num_blocks`` and ``max_len`` are read out of tensor data and become shapes.
    ``pack_padded_sequence`` also requires its lengths on the CPU, a host sync no
    graph can contain.

    EVERY packed document is processed, each as its own sequence with its own fresh
    hidden state. ``pack_padded_sequence`` cannot represent two sub-sequences inside
    one batch row, so blocks are re-laid out one per row, run, and scattered back.

    Peak memory is ``num_blocks * longest_block``, which exceeds ``batch * seq_len``
    when one long document shares a batch with many short ones. The transient is the
    padded re-layout only; the RNN itself sees the compacted PackedSequence.

    Args:
        rnn: nn.RNN module (or compatible RNN type like GRU, LSTM)
        x: Feature tensor of shape [batch_size, seq_len, features]
        input_ids: Token IDs of shape [batch_size, seq_len]
        eos_token_id: ID to split on when block_ids is None. Required in that
            case, with no default: 0 is ``PAD_ID``/``BOE_ID``, not a document
            separator, and splitting on padding produces a correctly shaped
            tensor with the wrong block layout.
        block_ids: Optional block IDs of shape [batch_size, seq_len]

    Raises:
        ValueError: If neither ``block_ids`` nor ``eos_token_id`` is given.

    Returns:
        Processed tensor of shape [batch_size, seq_len, hidden_size]
    """
    from praxis.utils import create_block_ids

    batch_size, seq_len = input_ids.size()
    device = x.device
    features = x.size(-1)

    if block_ids is None:
        if eos_token_id is None:
            raise ValueError(
                "packed_rnn_block needs either block_ids or eos_token_id: "
                "without a separator id there is nothing to split documents on."
            )
        block_ids = create_block_ids(input_ids, eos_token_id)

    # Block ids are a per-row cumsum, so a block is a contiguous run and
    # column 0 always opens one - which is what keeps a block from spanning
    # two batch rows once the sequence is flattened.
    starts = torch.ones_like(block_ids, dtype=torch.bool)
    starts[:, 1:] = block_ids[:, 1:] != block_ids[:, :-1]
    flat_starts = starts.reshape(-1)

    # Global block index per position, and each position's offset within it.
    block_index = flat_starts.cumsum(0) - 1
    num_blocks = int(flat_starts.sum())
    flat_pos = torch.arange(batch_size * seq_len, device=device)
    block_start_pos = flat_pos[flat_starts]
    within = flat_pos - block_start_pos[block_index]

    lengths = torch.zeros(num_blocks, dtype=torch.long, device=device)
    lengths.scatter_add_(0, block_index, torch.ones_like(block_index))
    max_len = int(lengths.max())

    # One block per row, then pack. Padding is never read back out: the
    # scatter below only gathers real (block, offset) pairs.
    laid_out = x.new_zeros(num_blocks, max_len, features)
    laid_out[block_index, within] = x.reshape(-1, features)

    packed_x = nn.utils.rnn.pack_padded_sequence(
        laid_out, lengths.cpu(), batch_first=True, enforce_sorted=False
    )
    packed_output, _ = rnn(packed_x)
    output, _ = rnn_utils.pad_packed_sequence(
        packed_output, batch_first=True, total_length=max_len
    )

    return output[block_index, within].reshape(batch_size, seq_len, -1)


class RecurrentBlock(nn.Module):
    """
    RecurrentBlock using GRU for efficient sequence processing.

    This block applies layer normalization followed by GRU processing, with a residual
    connection from input to output.
    """

    def __init__(self, dim: int, dim_out: Optional[int] = None, norm_eps: float = 1e-5):
        """
        Initialize RecurrentBlock.

        Args:
            dim: Input dimension
            dim_out: Output dimension (unused, kept for API compatibility)
            norm_eps: Epsilon for RMSNorm layer
        """
        super().__init__()
        self.norm = nn.RMSNorm(dim, eps=norm_eps)
        self.gru = nn.GRU(input_size=dim, hidden_size=dim, batch_first=True)

    def forward(
        self,
        x: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        block_ids: Optional[torch.LongTensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """
        Process input through RMSNorm, GRU and residual connection.

        Args:
            x: Input tensor of shape [batch_size, seq_len, dim]
            input_ids: Token IDs for sequence delimiting (used when block_ids is None)
            block_ids: Optional block IDs for sequence isolation

        Returns:
            Output tensor of shape [batch_size, seq_len, dim]
        """
        out = packed_rnn_block(
            self.gru,
            self.norm(x),
            input_ids=input_ids,
            eos_token_id=EOS_ID,
            block_ids=block_ids,
        )
        return out + x


# class RecurrentBlock(minGRU):
#     """
#     We replace transformer blocks in the encoder/decoder with something
#     that is more memory-efficient, and faster to compute.
#     """

#     def __init__(self, dim, dim_out=None, norm_eps=1e-5):
#         super().__init__(dim=dim, dim_out=dim_out, proj_out=True)
#         self.norm = nn.RMSNorm(dim, eps=norm_eps)

#     def forward(self, x: torch.Tensor, input_ids: torch.Tensor = None, *args, **kwargs):
#         out, _ = super().forward(self.norm(x), input_ids=input_ids)
#         return out + x


class RecurrentEncoder(nn.Module):
    """
    Recurrent encoder implementation using RecurrentBlock layers.

    This encoder replaces transformer blocks with recurrent blocks
    for more efficient processing of long sequences.
    """

    def __init__(self, config: ByteLatentConfig):
        """
        Initialize RecurrentEncoder.

        Args:
            config: Byte-latent configuration
        """
        super().__init__()
        self.config = config
        self.dropout = config.dropout
        self.training = False

        self.layers = nn.ModuleList(
            [
                RecurrentBlock(dim=config.dim_token_emb)
                for _ in range(config.n_layers_local_encoder)
            ]
        )

    def forward(
        self,
        tokens: torch.Tensor,
        embeds: Optional[torch.Tensor] = None,
        block_ids: Optional[torch.LongTensor] = None,
        *args,
        **kwargs,
    ) -> Tuple[Tuple[torch.Tensor, None], None]:
        """
        Forward pass through the recurrent encoder.

        Args:
            tokens: Input token IDs of shape [batch_size, seq_len]
            embeds: Optional pre-computed embeddings
            block_ids: Optional block IDs for sequence isolation

        Returns:
            Tuple containing:
                - Tuple of (hidden states, None)
                - None (for API compatibility)
        """
        # Input embeddings are always supplied by the encoder.
        h = embeds

        h = F.dropout(h, p=self.dropout, training=self.training)
        for i, layer in enumerate(self.layers):
            h = layer(h, input_ids=tokens, block_ids=block_ids)

        return (h, None), None


class RecurrentDecoder(nn.Module):
    """
    Recurrent decoder implementation using RecurrentBlock layers.

    This decoder replaces transformer blocks with recurrent blocks
    for more efficient processing of long sequences.
    """

    def __init__(self, config: ByteLatentConfig):
        """
        Initialize RecurrentDecoder.

        Args:
            config: Byte-latent configuration
        """
        super().__init__()
        self.config = config
        self.dropout = config.dropout
        self.training = False
        self.cross_attn_decoder = config.cross_attn_decoder
        self.cross_attn_k = config.cross_attn_k if config.cross_attn_decoder else None
        self.dim = config.dim_token_emb

        # Final feature norm. The classifier owns classification, so the
        # decoder carries no output projection.
        self.norm = nn.LayerNorm(config.dim_token_emb, eps=config.norm_eps)

        # Patch embedding projection
        self.patch_embedding_projection = None
        if config.dim_global != config.dim_token_emb:
            self.patch_embedding_projection = nn.Linear(
                config.dim_global, config.dim_token_emb, bias=False
            )
        self.merge = PatchMerge(config.dim_token_emb, getattr(config, "merge", "add"))

        self.layers = nn.ModuleList(
            [
                RecurrentBlock(dim=config.dim_token_emb)
                for _ in range(config.n_layers_local_decoder)
            ]
        )

    def forward(
        self,
        tokens: torch.Tensor,
        embeds: torch.Tensor,
        patch_embeds: Optional[torch.Tensor] = None,
        block_ids: Optional[torch.LongTensor] = None,
        *args,
        **kwargs,
    ) -> Tuple[torch.Tensor, None]:
        """
        Forward pass through the recurrent decoder.

        Args:
            tokens: Input token IDs of shape [batch_size, seq_len]
            embeds: Pre-computed embeddings from encoder
            patch_embeds: Optional patch embeddings
            block_ids: Optional block IDs for sequence isolation

        Returns:
            Tuple containing:
                - Output predictions of shape [batch_size, seq_len, vocab_size]
                - None (for API compatibility)

        Raises:
            AssertionError: If required embeddings are not provided
        """
        bs, seqlen = tokens.shape
        assert embeds is not None, "Embeddings must be provided"

        h = embeds

        if self.patch_embedding_projection is not None:
            assert patch_embeds is not None, "Patch embeddings must be passed."
            patch_embeds = self.patch_embedding_projection(patch_embeds)
            if self.cross_attn_k is not None:
                patch_embeds = patch_embeds.reshape(
                    bs, patch_embeds.shape[1] * self.cross_attn_k, self.dim
                )

        if patch_embeds is not None and not self.cross_attn_decoder:
            h = self.merge(h, patch_embeds)

        h = F.dropout(h, p=self.dropout, training=self.training)
        for i, layer in enumerate(self.layers):
            h = layer(h, input_ids=tokens, block_ids=block_ids)

        h_preds = self.norm(h)
        h_preds = F.dropout(h_preds, p=self.dropout, training=self.training)
        return h_preds


class RecurrentEntropyModel(nn.Module):
    """
    Recurrent model for entropy prediction.

    Used for entropy-based patching to determine where to create patch boundaries
    based on prediction difficulty.
    """

    vocab_facing = ("output",)

    def __init__(
        self,
        vocab_size: int = 256,
        dim: int = 256,
        dropout: float = 0,
        n_layers: int = 1,
    ):
        """
        Initialize RecurrentEntropyModel.

        Args:
            vocab_size: Size of the vocabulary
            dim: Hidden dimension size
            dropout: Dropout probability (unused, kept for API compatibility)
            n_layers: Number of recurrent layers
        """
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, dim)  # byte embedding

        self.blocks = nn.ModuleList()
        for i in range(n_layers):
            self.blocks.append(RecurrentBlock(dim=dim, norm_eps=1e-5))

        # Project to byte probabilities
        self.norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, vocab_size)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """
        Forward pass through the entropy model.

        Args:
            x: Input token IDs of shape [batch_size, seq_len]

        Returns:
            Output logits of shape [batch_size, seq_len, vocab_size]
        """
        # x: [batch, seq_len]
        input_ids = x
        x = self.embedding(x)  # [batch, seq_len, dim]

        for block in self.blocks:
            x = block(x, input_ids=input_ids)

        return self.output(self.norm(x))


class ConvBlock(nn.Module):
    """
    Convolutional block with same interface as RecurrentBlock.
    Uses dilated causal convolution with residual connection.
    """

    def __init__(
        self,
        dim: int,
        norm_eps: float = 1e-5,
        dilation: int = 0,
        padding: int = 0,
        kernel_size: int = 3,
    ):
        """
        Initialize ConvBlock.

        Args:
            dim: Input dimension
            norm_eps: Epsilon for RMSNorm layer
            dilation: Dilation factor for the convolutional layer
            padding: Padding amount for causal convolution
            kernel_size: Size of the convolutional kernel
        """
        super().__init__()
        self.norm = nn.RMSNorm(dim, eps=norm_eps)

        # Causal padding to match sequence length
        self.padding = padding

        # Project to 2*dim for GLU gating
        self.conv = nn.Conv1d(
            dim, dim * 2, kernel_size=kernel_size, dilation=dilation, padding=padding
        )
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        block_ids: Optional[torch.LongTensor] = None,
        segment_positions: Optional[torch.LongTensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """
        Process input through normalization, causal convolution, and residual connection.

        Args:
            x: Input tensor of shape [batch_size, seq_len, dim]
            input_ids: Token IDs (unused, kept for API compatibility)
            block_ids: Currently ignored. Dilated causal conv kernels span
                fixed strides; per-position block masking would require
                per-block reshape, which is not implemented here.
            segment_positions: Optional [batch_size, seq_len] index of each
                position within its segment (0 where one starts). A tap that
                would reach before its position's segment reads zero, so no
                position sees an earlier segment.

        Returns:
            Output tensor of shape [batch_size, seq_len, dim]
        """
        # x: [batch, seq_len, dim]
        normed = self.norm(x)

        if segment_positions is not None:
            out = self._fenced_conv(normed, segment_positions)
        else:
            # Reshape for convolution
            conv_in = normed.transpose(1, 2)  # [batch, dim, seq_len]

            # Apply convolution
            conv_out = self.conv(conv_in)

            # Remove extra padding to maintain causality
            if self.padding > 0:
                conv_out = conv_out[..., : -self.padding]

            # Reshape back to [batch, seq_len, dim * 2]
            out = conv_out.transpose(1, 2)

        # GLU gating: split channels, gate with sigmoid
        content, gate = out.chunk(2, dim=-1)
        gated = content * torch.sigmoid(gate)

        return self.proj(gated) + x

    def _fenced_conv(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """The causal convolution one tap at a time, each tap zeroed where it
        reaches back past the start of its position's segment."""
        N = x.shape[1]
        size, dilation = self.conv.kernel_size[0], self.conv.dilation[0]
        out = self.conv.bias
        for i in range(size):
            lag = (size - 1 - i) * dilation
            tap = F.pad(x, (0, 0, lag, 0))[:, :N] if lag else x
            keep = (positions >= lag).unsqueeze(-1).to(x.dtype)
            out = out + F.linear(tap * keep, self.conv.weight[:, :, i])
        return out


class ConvEncoder(nn.Module):
    """
    Convolutional encoder implementation using ConvBlock layers with dilated convolutions.

    This encoder uses a stack of dilated convolutional layers where each layer has
    exponentially increasing dilation factor to capture long-range dependencies
    while maintaining efficiency.
    """

    def __init__(self, config: ByteLatentConfig):
        """
        Initialize ConvEncoder.

        Args:
            config: Byte-latent configuration
        """
        super().__init__()
        self.config = config

        self.layers = nn.ModuleList()
        for i in range(config.n_layers_local_encoder):
            kernel_size = 3
            dilation = 2**i
            padding = (kernel_size - 1) * dilation  # Causal padding
            self.layers.append(
                ConvBlock(
                    config.dim_token_emb,
                    config.norm_eps,
                    dilation,
                    padding,
                    kernel_size,
                ),
            )
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        embeds: Optional[torch.Tensor] = None,
        block_ids: Optional[torch.LongTensor] = None,
        *args,
        **kwargs,
    ) -> Tuple[Tuple[torch.Tensor, None], None]:
        """
        Forward pass through the convolutional encoder.

        Args:
            tokens: Input token IDs of shape [batch_size, seq_len]
            embeds: Optional pre-computed embeddings
            block_ids: Accepted for API parity; not honored by dilated conv.

        Returns:
            Tuple containing:
                - Tuple of (hidden states, None)
                - None (for API compatibility)
        """
        # Input embeddings are always supplied by the encoder.
        h = embeds

        for layer in self.layers:
            h = self.dropout(h)
            h = layer(h, input_ids=tokens, block_ids=block_ids)

        return (h, None), None


class ConvDecoder(nn.Module):
    """
    Convolutional decoder implementation using ConvBlock layers.

    This decoder uses dilated causal convolutions to process sequences efficiently
    while maintaining autoregressive properties.
    """

    def __init__(self, config: ByteLatentConfig):
        """
        Initialize ConvDecoder.

        Args:
            config: Byte-latent configuration
        """
        super().__init__()
        self.config = config
        self.cross_attn_decoder = config.cross_attn_decoder
        self.cross_attn_k = config.cross_attn_k if config.cross_attn_decoder else None

        # Final feature norm. The classifier owns classification, so the
        # decoder carries no output projection.
        self.norm = nn.LayerNorm(config.dim_token_emb, eps=config.norm_eps)

        # Patch embedding projection
        self.patch_embedding_projection = None
        if config.dim_global != config.dim_token_emb:
            self.patch_embedding_projection = nn.Linear(
                config.dim_global, config.dim_token_emb, bias=False
            )
        self.merge = PatchMerge(config.dim_token_emb, getattr(config, "merge", "add"))

        self.layers = nn.ModuleList()
        for i in range(config.n_layers_local_decoder):
            kernel_size = 3
            dilation = 2**i
            padding = (kernel_size - 1) * dilation  # Causal padding
            self.layers.append(
                ConvBlock(
                    config.dim_token_emb,
                    config.norm_eps,
                    dilation,
                    padding,
                    kernel_size,
                ),
            )
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        tokens: torch.Tensor,
        embeds: torch.Tensor,
        patch_embeds: Optional[torch.Tensor] = None,
        block_ids: Optional[torch.LongTensor] = None,
        segment_positions: Optional[torch.LongTensor] = None,
        *args,
        **kwargs,
    ) -> Tuple[torch.Tensor, None]:
        """
        Forward pass through the convolutional decoder.

        Args:
            tokens: Input token IDs of shape [batch_size, seq_len]
            embeds: Pre-computed embeddings from encoder
            patch_embeds: Optional patch embeddings
            block_ids: Accepted for API parity; not honored by dilated conv.
            segment_positions: Optional index of each position within its
                segment; every layer stops at segment starts (see ConvBlock).

        Returns:
            Tuple containing:
                - Output predictions of shape [batch_size, seq_len, vocab_size]
                - None (for API compatibility)

        Raises:
            AssertionError: If required embeddings are not provided
        """
        bs, seqlen = tokens.shape
        assert embeds is not None, "Embeddings must be provided"

        h = embeds

        if self.patch_embedding_projection is not None:
            assert patch_embeds is not None, "Patch embeddings must be passed."
            patch_embeds = self.patch_embedding_projection(patch_embeds)
            if self.cross_attn_k is not None:
                patch_embeds = patch_embeds.reshape(
                    bs, patch_embeds.shape[1] * self.cross_attn_k, self.dim
                )

        if patch_embeds is not None and not self.cross_attn_decoder:
            h = self.merge(h, patch_embeds)

        for layer in self.layers:
            h = self.dropout(h)
            h = layer(
                h,
                input_ids=tokens,
                block_ids=block_ids,
                segment_positions=segment_positions,
            )

        h_preds = self.norm(h)
        h_preds = self.dropout(h_preds)
        return h_preds


class ConvEntropyModel(nn.Module):
    """
    Convolutional model for entropy prediction.

    Uses a stack of dilated convolutions to efficiently model token sequences
    for entropy-based patching.
    """

    vocab_facing = ("output",)

    def __init__(
        self,
        vocab_size: int = 256,
        channels: int = 256,
        dropout: float = 0,
        n_layers: int = 1,
        kernel_size: int = 3,
    ):
        """
        Initialize ConvEntropyModel.

        Args:
            vocab_size: Size of the vocabulary
            channels: Number of channels in the hidden layers
            dropout: Dropout probability
            n_layers: Number of convolutional layers
            kernel_size: Size of the convolutional kernel
        """
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, channels)  # byte embedding

        # Stack of dilated convolutions
        self.convs = nn.ModuleList()
        for i in range(n_layers):
            dilation = 2**i
            padding = (kernel_size - 1) * dilation  # Causal padding
            self.convs.append(
                nn.Sequential(
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size=kernel_size,
                        padding=padding,
                        dilation=dilation,
                    ),
                    nn.Dropout(dropout),
                )
            )

        self.activation = nn.ReLU()

        # Project to byte probabilities
        self.norm = nn.LayerNorm(channels)
        self.output = nn.Linear(channels, vocab_size)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """
        Forward pass through the convolutional entropy model.

        Args:
            x: Input token IDs of shape [batch_size, seq_len]

        Returns:
            Output logits of shape [batch_size, seq_len, vocab_size]
        """
        # x: [batch, seq_len]
        x = self.embedding(x).transpose(1, 2)  # [batch, channels, seq_len]

        # Causal convolution stack
        for conv in self.convs:
            out = conv(x)
            out = out[..., : x.size(-1)]
            x = self.activation(out) + x

        x = x.transpose(1, 2)  # [batch, seq_len, channels]
        return self.output(self.norm(x))


class TransformerBlock(nn.Module):
    """
    Transformer block with sliding window attention using proper praxis components.

    This block uses the SlidingWindowFlexAttention and MultiLayerPerceptron
    from the praxis registry for proper integration.
    """

    def __init__(
        self,
        config,
        window_size: int = 512,
    ):
        """
        Initialize TransformerBlock.

        Args:
            config: Configuration object with model parameters
            window_size: Size of sliding attention window
        """
        super().__init__()

        # Import proper components from praxis
        from praxis.attention import SelfAttention
        from praxis.dense import MultiLayerPerceptron

        # Create attention config with window_size for sliding window support
        class AttentionConfig:
            def __init__(self, base_config, window_size):
                self.hidden_size = base_config.dim_token_emb
                self.num_heads = getattr(base_config, "num_heads", 8)
                self.num_queries = 1  # Standard MHA
                self.dropout = base_config.dropout
                # A masked position needs the bytes on both sides of it, so
                # these local blocks follow the objective like everything else.
                self.causal = getattr(base_config, "causal", True)
                self.head_size = None  # Will use default: hidden_size // num_heads
                self.encoding = getattr(base_config, "encoding", "rope")
                self.window_size = window_size
                # The encoding registry sizes per-depth parameters from this
                # (RoPE learns a theta per depth). This local block runs once
                # per forward rather than in the recurrent loop, so it has a
                # single depth to index.
                self.depth = 1

        # SelfAttention with sliding window
        attn_config = AttentionConfig(config, window_size)
        self.attention = SelfAttention(attn_config)

        # Layer normalization
        self.norm1 = nn.LayerNorm(config.dim_token_emb, eps=config.norm_eps)
        self.norm2 = nn.LayerNorm(config.dim_token_emb, eps=config.norm_eps)

        # Feed-forward network using praxis MLP
        class MLPConfig:
            def __init__(self, base_config):
                self.hidden_size = base_config.dim_token_emb
                self.dropout = base_config.dropout
                self.activation = getattr(base_config, "activation", "relu")

        mlp_config = MLPConfig(config)
        self.feedforward = MultiLayerPerceptron(
            mlp_config,
            input_dim=config.dim_token_emb,
            hidden_dim=config.dim_token_emb * 4,
        )

    def forward(
        self,
        x: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        block_ids: Optional[torch.LongTensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """
        Process input through sliding window attention and feed-forward.

        Args:
            x: Input tensor of shape [batch_size, seq_len, dim]
            input_ids: Token IDs (unused, kept for API compatibility)
            block_ids: Optional block IDs forwarded to SelfAttention so it
                can build block-diagonal masks when supported.

        Returns:
            Output tensor of shape [batch_size, seq_len, dim]
        """
        # Self-attention with residual connection
        norm_x = self.norm1(x)
        attn_output, _, _ = self.attention(norm_x, block_ids=block_ids)
        attn_output = x + attn_output

        # Feed-forward with residual connection
        norm_attn = self.norm2(attn_output)
        ff_output = self.feedforward(norm_attn)
        output = attn_output + ff_output

        return output


class TransformerEncoder(nn.Module):
    """
    Transformer encoder implementation using TransformerBlock layers with sliding window attention.

    This encoder replaces convolutional/recurrent blocks with transformer blocks
    for the original BLT vision while maintaining efficiency through sliding window attention.
    """

    def __init__(self, config: ByteLatentConfig):
        """
        Initialize TransformerEncoder.

        Args:
            config: Byte-latent configuration
        """
        super().__init__()
        self.config = config
        self.dropout = config.dropout
        self.training = False

        # Transformer layers with sliding window attention
        window_size = getattr(config, "sliding_window_size", 512)

        self.layers = nn.ModuleList(
            [
                TransformerBlock(config, window_size=window_size)
                for _ in range(config.n_layers_local_encoder)
            ]
        )

    def forward(
        self,
        tokens: torch.Tensor,
        embeds: Optional[torch.Tensor] = None,
        block_ids: Optional[torch.LongTensor] = None,
        *args,
        **kwargs,
    ) -> Tuple[Tuple[torch.Tensor, None], None]:
        """
        Forward pass through the transformer encoder.

        Args:
            tokens: Input token IDs of shape [batch_size, seq_len]
            embeds: Optional pre-computed embeddings
            block_ids: Optional block IDs for sequence isolation

        Returns:
            Tuple containing:
                - Tuple of (hidden states, None)
                - None (for API compatibility)
        """
        # Input embeddings are always supplied by the encoder.
        h = embeds

        h = F.dropout(h, p=self.dropout, training=self.training)

        for layer in self.layers:
            h = layer(h, input_ids=tokens, block_ids=block_ids)

        return (h, None), None


class TransformerDecoder(nn.Module):
    """
    Transformer decoder implementation using TransformerBlock layers with sliding window attention.

    This decoder replaces convolutional/recurrent blocks with transformer blocks
    for efficient processing of long sequences.
    """

    def __init__(self, config: ByteLatentConfig):
        """
        Initialize TransformerDecoder.

        Args:
            config: Byte-latent configuration
        """
        super().__init__()
        self.config = config
        self.dropout = config.dropout
        self.training = False
        self.cross_attn_decoder = config.cross_attn_decoder
        self.cross_attn_k = config.cross_attn_k if config.cross_attn_decoder else None
        self.dim = config.dim_token_emb

        # Final feature norm. The classifier owns classification, so the
        # decoder carries no output projection.
        self.norm = nn.LayerNorm(config.dim_token_emb, eps=config.norm_eps)

        # Patch embedding projection
        self.patch_embedding_projection = None
        if config.dim_global != config.dim_token_emb:
            self.patch_embedding_projection = nn.Linear(
                config.dim_global, config.dim_token_emb, bias=False
            )
        self.merge = PatchMerge(config.dim_token_emb, getattr(config, "merge", "add"))

        # Transformer layers with sliding window attention
        window_size = getattr(config, "sliding_window_size", 512)

        self.layers = nn.ModuleList(
            [
                TransformerBlock(config, window_size=window_size)
                for _ in range(config.n_layers_local_decoder)
            ]
        )

    def forward(
        self,
        tokens: torch.Tensor,
        embeds: torch.Tensor,
        patch_embeds: Optional[torch.Tensor] = None,
        block_ids: Optional[torch.LongTensor] = None,
        *args,
        **kwargs,
    ) -> Tuple[torch.Tensor, None]:
        """
        Forward pass through the transformer decoder.

        Args:
            tokens: Input token IDs of shape [batch_size, seq_len]
            embeds: Pre-computed embeddings from encoder
            patch_embeds: Optional patch embeddings
            block_ids: Optional block IDs for sequence isolation

        Returns:
            Tuple containing:
                - Output predictions of shape [batch_size, seq_len, vocab_size]
                - None (for API compatibility)

        Raises:
            AssertionError: If required embeddings are not provided
        """
        bs, seqlen = tokens.shape
        assert embeds is not None, "Embeddings must be provided"

        h = embeds

        if self.patch_embedding_projection is not None:
            assert patch_embeds is not None, "Patch embeddings must be passed."
            patch_embeds = self.patch_embedding_projection(patch_embeds)
            if self.cross_attn_k is not None:
                patch_embeds = patch_embeds.reshape(
                    bs, patch_embeds.shape[1] * self.cross_attn_k, self.dim
                )

        if patch_embeds is not None and not self.cross_attn_decoder:
            h = self.merge(h, patch_embeds)

        h = F.dropout(h, p=self.dropout, training=self.training)

        for layer in self.layers:
            h = layer(h, input_ids=tokens, block_ids=block_ids)

        h_preds = self.norm(h)
        h_preds = F.dropout(h_preds, p=self.dropout, training=self.training)
        return h_preds


class TransformerEntropyModel(nn.Module):
    """
    Transformer model for entropy prediction.

    Uses transformer blocks with sliding window attention to efficiently model
    token sequences for entropy-based patching.
    """

    vocab_facing = ("output",)

    def __init__(
        self,
        vocab_size: int = 256,
        dim: int = 256,
        dropout: float = 0,
        n_layers: int = 1,
        num_heads: int = 8,
        window_size: int = 512,
    ):
        """
        Initialize TransformerEntropyModel.

        Args:
            vocab_size: Size of the vocabulary
            dim: Hidden dimension size
            dropout: Dropout probability
            n_layers: Number of transformer layers
            num_heads: Number of attention heads
            window_size: Size of sliding attention window
        """
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, dim)

        # Create a minimal config for TransformerBlock
        class EntropyConfig:
            def __init__(self):
                self.dim_token_emb = dim
                self.dropout = dropout
                self.norm_eps = 1e-5
                self.num_heads = num_heads
                self.activation = "relu"

        entropy_config = EntropyConfig()
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(entropy_config, window_size=window_size)
                for _ in range(n_layers)
            ]
        )

        # Project to byte probabilities
        self.norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, vocab_size)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        """
        Forward pass through the transformer entropy model.

        Args:
            x: Input token IDs of shape [batch_size, seq_len]

        Returns:
            Output logits of shape [batch_size, seq_len, vocab_size]
        """
        # x: [batch, seq_len]
        input_ids = x
        x = self.embedding(x)  # [batch, seq_len, dim]

        for block in self.blocks:
            x = block(x, input_ids=input_ids)

        return self.output(self.norm(x))
