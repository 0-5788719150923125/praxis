"""Praxis model configuration.

`PraxisConfig` is a HuggingFace `PretrainedConfig`: the single object that holds
every architecture hyperparameter and is what gets serialized to `config.json`.
"""

from typing import List, Optional, Union

from transformers import PretrainedConfig

from praxis.migrations import pop_legacy_config_keys


class PraxisConfig(PretrainedConfig):
    """All of Praxis's architecture knobs in one HuggingFace config object.

    The string-valued fields (`block_type`, `attention_type`, `encoder_type`,
    `classifier_type`, ...) are registry keys: each names an implementation that
    `modeling.py` looks up in the matching `*_REGISTRY` to build the model, so
    swapping an architecture is a config change, not a code change. `model_type
    = "praxis"` registers it with the HF `Auto*` classes.
    """

    model_type = "praxis"

    def __init__(
        self,
        embed_size: int = 192,
        hidden_size: int = 256,
        num_heads: int = 4,
        num_queries: int = 2,
        head_size: Optional[int] = None,
        k_heads: Optional[int] = None,
        kv_rank: Optional[int] = None,
        depth: Optional[int] = None,
        router_experts: int = 1,
        num_layers: int = 2,
        dropout: float = 0.0,
        epsilon: float = 1e-5,
        vocab_size: int = 8192,
        byte_vocab_size: Optional[int] = None,
        # Buckets per n-gram hash table, scalar or one per window size. Sizes
        # the input hash embedding independently of any vocabulary, which under
        # a byte tokenizer is a constant 256 and tells you nothing about how
        # many distinct byte n-grams need distinct codes. None = fall back to
        # vocab_size (what every config predating the flag was doing).
        hash_buckets=None,
        # Entries in the encoder's VQ codebook. None = fall back to vocab_size,
        # same legacy path.
        codebook_size: Optional[int] = None,
        # Experts in a retrieval feedforward's bank (peer profiles), a perfect
        # square. None = budgeted against the dense feedforward it replaces.
        expert_bank: Optional[int] = None,
        # Amount added to a raw byte to get its id, taken from the tokenizer.
        # 4 = BLT layout with control ids 0-3; 0 = pure 256-byte alphabet.
        byte_offset: int = 4,
        max_position_embeddings: int = 32768,
        block_size: int = 512,
        activation: str = "mish",
        # One activation instance per recurrent pass, so a reused block can
        # shape its nonlinearity differently at each depth. Free for
        # parameter-free activations (they collapse to one shared instance)
        # and inert on non-recurrent stacks. Set false to ablate.
        depth_activations: bool = True,
        block_type: str = "transformer",
        embeddings: Optional[str] = None,  # override block_type-keyed embedding choice
        expert: str = "glu",
        encoding: str = "rope",
        router_type: Optional[str] = None,
        orchestration_type: str = "none",
        controller_type: str = "base",
        attention_type: str = "modular",
        memory_type: str = "none",
        encoder_type: Optional[str] = None,
        decoder_type: str = "sequential",
        residual_type: str = "standard",
        compression_type: str = "none",
        sorting_type: str = "none",
        norm_type: str = "rms_norm",
        classifier_type: str = "forward",
        # Ghost features: derive part of the model's weight shape from a
        # smaller real tensor by fixed signed permutation, instead of
        # storing it. A registry profile names BOTH the target regex and
        # the expansion rule, so the arms of the experiment (algebra vs
        # frozen-random vs parameter-matched low-rank) are one key.
        # See praxis/ghost/__init__.py. "none" = store every weight.
        transform_type: str = "none",
        halting_type: Optional[str] = None,
        # Keys and values from a learned mix of several hidden states
        # (praxis/attention/source_mixing.py). "none" = each layer's own input.
        kv_mixing: str = "none",
        # State written and read inside one forward pass, at every loop
        # (praxis/fast_weights). "none" = no fast weights.
        fast_weights: str = "none",
        # Exact computation on the numbers in the text, chosen by the model
        # (praxis/operators). "none" = none.
        operators: str = "none",
        # A memory of the order things came in, as a route around two loops
        # (praxis/winding). "none" = none.
        winding: str = "none",
        # Image conditioning (praxis/vision). "none" = text only. The sizes are
        # flags of their own: the image side, the patch side, the encoder depth.
        vision_type: str = "none",
        image_size: int = 128,
        image_patch_size: int = 16,
        vision_depth: int = 4,
        # Non-autoregressive training. When set, the model is bidirectional
        # (``causal`` stays False), labels are unshifted, and generation is
        # iterative refinement. Incompatible with MTP, speculative decode and
        # the KV cache, all of which assume a left-to-right factorisation.
        diffusion_type: Optional[str] = None,
        diffusion_steps: int = 16,
        # The id written in place of a corrupted token. Derived by the CLI from
        # the tokenizer's alphabet (one past the last real id); only set here
        # when a checkpoint carries it.
        mask_token_id: Optional[int] = None,
        width_type: Optional[str] = None,
        # INFERENCE-ONLY, and excluded from the run hash on purpose. Both
        # decoding paths are trained by the same objectives, so which one a run
        # generates with is not part of the model's identity - making it a
        # registry profile would force a whole separate training run just to
        # compare decoders. None lets the encoder pick its own default.
        generation_mode: Optional[str] = None,
        mtp_type: Optional[str] = None,
        mtp_depth: int = 1,
        mono_type: Optional[str] = None,
        rl_type=None,  # name, comma-string, or list of RL tasks (None disables)
        rl_weight: float = 0.1,
        grpo_group_size: int = 8,
        forward_weight: float = 0.666666,
        task_weights: Optional[dict] = None,
        no_mask_prompts: bool = False,
        linear: bool = False,
        differential: bool = False,
        stickbreaking: bool = False,
        memory: bool = False,
        mta: bool = False,
        mega: bool = False,
        gated: bool = False,
        evolve: bool = False,
        scaled: bool = False,
        mla: bool = False,
        hivemind: bool = False,
        tie_weights: bool = False,
        regularizers: Optional[List[str]] = None,  # None -> default; [] -> none
        window_size: Optional[int] = None,
        bidirectional: bool = False,
        initial_peers: List[str] = [],
        checkpoint_every: int = 0,
        loss_func: str = "cross_entropy",
        strategy: str = "naive",
        device_map: Union[str, dict] = "cpu",
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        sep_token_id: int = 3,
        seed: int = 42,
        debug: bool = False,
        meta: List[str] = [],
        # LR warmup horizon (optimizer steps) and the microbatch->optimizer-step
        # accumulation factor. Set by the CLI from batch/target_batch_size so the
        # encoder can lock its schedules to the same boundary the LR peaks at.
        warmup_steps: int = 0,
        grad_accumulation: int = 1,
        **kwargs,
    ):
        # Configs saved before a rename (a checkpoint's config.json) carry the
        # old key, which would otherwise land in kwargs and be ignored.
        legacy = pop_legacy_config_keys(kwargs)
        # Derived below, so a stored value from a checkpoint's config is
        # ignored rather than assigned to a read-only property.
        kwargs.pop("causal", None)

        # Snapshot the declared arguments so each can be assigned automatically.
        declared = dict(locals())
        del declared["legacy"]
        declared.update(legacy)

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            sep_token_id=sep_token_id,
            tie_word_embeddings=tie_weights,  # HF's name for tie_weights
            **kwargs,
        )

        # Every declared argument becomes a same-named attribute.
        skip = {"self", "kwargs", "__class__", "tie_weights"}
        for name, value in declared.items():
            if name not in skip:
                setattr(self, name, value)

        assert (
            seed == self.seed
        ), "the seed attribute is not set to input seed value, likely a bug in the argument copying code"

        # Derived / constant attributes that aren't direct argument copies.
        self.depth = depth if depth is not None else num_layers
        self.num_hidden_layers = self.depth  # HF cache expects this name

    @property
    def causal(self) -> bool:
        """Whether attention masks the future, derived from the objective.

        A next-token loss requires the mask; a diffusion loss requires its
        absence, because the token being scored was replaced with an absorbing
        symbol before the model saw the sequence. The two cannot be set
        independently without the model reading its own answer.
        """
        return not getattr(self, "diffusion_type", None)
