"""Configuration building for PraxisConfig."""

import inspect

from praxis import registry


def _encoder_owns_embeddings(encoder_type) -> bool:
    """Whether the named encoder builds its own (tokenizer-vocab-sized) input
    embeddings. Registry entries are functools.partial, so read the flag off the
    underlying class via ``.func``."""
    if not encoder_type:
        return False

    builder = registry.namespace("encoders").get(encoder_type)
    cls = getattr(builder, "func", builder)
    return bool(getattr(cls, "owns_embeddings", False))


class ConfigBuilder:
    """Builds PraxisConfig from parsed arguments."""

    @staticmethod
    def create_praxis_config(args=None, tokenizer=None):
        """
        Create a PraxisConfig object from CLI arguments.
        Automatically maps CLI arguments to PraxisConfig parameters based on the config's signature.

        Args:
            args: Parsed arguments object
            tokenizer: Optional tokenizer for token IDs

        Returns:
            PraxisConfig: Configuration object ready for model initialization
        """
        from praxis import PraxisConfig

        # Get PraxisConfig's __init__ parameters to know what it accepts
        config_signature = inspect.signature(PraxisConfig.__init__)
        valid_config_params = set(config_signature.parameters.keys()) - {
            "self",
            "kwargs",
        }

        # Extract and transform arguments
        config_kwargs = {}

        # Mapping of CLI argument names to config parameter names (for renamed parameters)
        arg_to_config_mapping = {
            "ffn_type": "expert",
            "encoding_type": "encoding",
            # `--activation-type` matches the other registry flags; the config
            # field it feeds keeps the name every module reads.
            "activation_type": "activation",
        }

        # Experiment/environment activator flags should not leak into PraxisConfig.
        from praxis.cli import get_loader_flag_attrs

        loader_flag_attrs = get_loader_flag_attrs()

        # Experimental kwargs (from experiment files, not in PraxisConfig signature)
        experimental_kwargs = {}

        # `--activation` became `--activation-type` (every other registry flag
        # already ended in `-type`). Nothing sets `args.activation` any more, so
        # its presence means an experiment YAML still carries the old key - and
        # because both map to the same config field, it would silently outrank
        # the flag rather than failing. Say so instead.
        if hasattr(args, "activation"):
            raise ValueError(
                "Experiment config uses the removed `activation:` key. Rename it "
                "to `activation_type:` (matching --activation-type). Its value may "
                "be a name, a `{type, values}` mixture, or a map of "
                "gate/value/expert slots."
            )

        # `num_experts` became `router_experts`: only the routers read it, and a
        # retrieval feedforward's bank is `expert_bank`. An experiment YAML that
        # still carries the old key would otherwise be dropped without a word.
        if hasattr(args, "num_experts"):
            raise ValueError(
                "Experiment config uses the removed `num_experts:` key. Rename it to "
                "`router_experts:` (matching --router-experts) for a router's count; "
                "a PEER feedforward's bank is `expert_bank:`."
            )

        # Process all arguments from CLI
        for arg_name in vars(args):
            if arg_name in loader_flag_attrs:
                continue

            arg_value = getattr(args, arg_name)

            # Skip None values
            if arg_value is None:
                continue

            # Check if this arg needs to be mapped to a different config param name
            config_param = arg_to_config_mapping.get(arg_name, arg_name)

            # Include parameters that PraxisConfig explicitly accepts
            if config_param in valid_config_params:
                config_kwargs[config_param] = arg_value
            else:
                # This might be an experimental parameter from an experiment file
                # Store it separately so we can pass it to PraxisConfig
                experimental_kwargs[config_param] = arg_value

        # Handle the new defaulting logic:
        # num_layers defaults to 2 (set in CLI)
        # router_experts defaults to 1 (set in CLI) - no mixture by default
        # depth defaults to num_layers if not specified

        # Get num_layers (should always be present from CLI defaults)
        num_layers = config_kwargs.get("num_layers", 2)

        # depth defaults to num_layers if not specified
        if "depth" not in config_kwargs or config_kwargs.get("depth") is None:
            config_kwargs["depth"] = num_layers

        # Gate byte-token-specific behavior (bits-per-byte metric, readable
        # terminal length, repetition defaults). Pure tokenizer concern;
        # byte-latent encoders force tokenizer_type='byte_level' upstream.
        tokenizer_type = getattr(args, "tokenizer_type", None)
        byte_level = tokenizer_type == "byte_level"
        if byte_level and "byte_level" in valid_config_params:
            config_kwargs["byte_level"] = True

        if "max_position_embeddings" in valid_config_params:
            explicit = getattr(args, "max_position_embeddings", None)
            # Sequence multipliers trade batch size for sequence length, so
            # positional capacity must cover the longest batch the tiers emit.
            from praxis.data.datasets.manager import max_sequence_multiplier

            block_size = getattr(args, "block_size", None)
            batch_size = getattr(args, "batch_size", None)
            required = None
            if block_size and batch_size:
                required = block_size * max_sequence_multiplier(batch_size)
            if explicit is not None:
                if required is not None and explicit < required:
                    print(
                        f"[CONFIG] max_position_embeddings={explicit} cannot cover "
                        f"sequence-multiplied batches; raising to {required}."
                    )
                    explicit = required
                config_kwargs["max_position_embeddings"] = explicit

        # Handle tokenizer IDs if tokenizer is provided
        if tokenizer is not None:
            token_id_mappings = [
                ("pad_token_id", "pad_token_id"),
                ("bos_token_id", "bos_token_id"),
                ("eos_token_id", "eos_token_id"),
                ("sep_token_id", "sep_token_id"),
            ]
            for tokenizer_attr, config_param in token_id_mappings:
                if (
                    hasattr(tokenizer, tokenizer_attr)
                    and config_param in valid_config_params
                ):
                    config_kwargs[config_param] = getattr(tokenizer, tokenizer_attr)

            # Sync the tokenizer's reported vocab_size into the model
            # config and args. For Standard tokenizers this captures the
            # actual trained vocab (may differ from the CLI target).
            # For byte/char tokenizers ``vocab_size`` is the model-facing
            # value already (the byte-level alphabet is exposed
            # separately as ``byte_alphabet_size``), so this is a no-op.
            tok_vocab = getattr(tokenizer, "vocab_size", None)
            if (
                isinstance(tok_vocab, int)
                and tok_vocab > 0
                and "vocab_size" in valid_config_params
            ):
                config_kwargs["vocab_size"] = tok_vocab
                if args is not None:
                    setattr(args, "vocab_size", tok_vocab)

            # Encoders that own their embeddings (e.g. CALM) size to the
            # tokenizer's true vocabulary, not the (hash-overloaded) vocab_size.
            # Byte/char tokenizers expose it as byte_alphabet_size.
            byte_vocab = getattr(tokenizer, "byte_alphabet_size", None)
            if (
                isinstance(byte_vocab, int)
                and byte_vocab > 0
                and "byte_vocab_size" in valid_config_params
            ):
                # Left at the tokenizer's own width here. Under diffusion the
                # block below widens it by one for the absorbing symbol, and
                # owns both halves of that so the id and the width cannot
                # disagree - widening in two places put the mask id one past
                # its own table.
                config_kwargs["byte_vocab_size"] = byte_vocab

            # Diffusion needs one id the data can never contain: the absorbing
            # state a corrupted position is replaced with. It goes one past the
            # alphabet, so every existing id keeps its meaning and the width
            # grows by exactly 1. The extra logit is never a target - that is
            # the cost of not stealing a real token.
            #
            # Derived for ANY tokenizer, not just byte ones. It used to live
            # inside the byte_alphabet_size branch above, which a subword
            # tokenizer (tokenmonster, bpe) never enters - so `mask_token_id`
            # stayed None and the diffusion module masked with None.
            if getattr(args, "diffusion_type", None) and (
                "mask_token_id" in valid_config_params
            ):
                # `vocab_size` is not always the highest id a tokenizer can
                # emit: HF registers ADDED tokens past it, and `len(tokenizer)`
                # is the number that counts them. Taking the max means the mask
                # symbol lands past every real id rather than on top of an added
                # one - which would be silent, since a collision only shows up
                # as the model being asked to reconstruct a token that is also
                # the symbol for "reconstruct me".
                if isinstance(byte_vocab, int) and byte_vocab > 0:
                    alphabet = byte_vocab  # already counts the tool specials
                else:
                    alphabet = config_kwargs.get(
                        "vocab_size", getattr(args, "vocab_size", 0)
                    )
                    try:
                        alphabet = max(alphabet, len(tokenizer))
                    except TypeError:
                        pass
                if not isinstance(alphabet, int) or alphabet <= 0:
                    raise ValueError(
                        "--diffusion-type needs a sized vocabulary to place its mask "
                        f"symbol past; the tokenizer reported {alphabet!r}"
                    )
                config_kwargs["mask_token_id"] = alphabet
                if args is not None:
                    setattr(args, "mask_token_id", alphabet)
                # Widen whichever width the model actually indexes with: the
                # byte alphabet when there is one (it sizes the byte embedding
                # table and the classifier), otherwise the model vocab.
                if isinstance(byte_vocab, int) and byte_vocab > 0:
                    config_kwargs["byte_vocab_size"] = alphabet + 1
                else:
                    config_kwargs["vocab_size"] = alphabet + 1
                    if args is not None:
                        setattr(args, "vocab_size", alphabet + 1)

            # The byte->id offset travels with the alphabet: a tokenizer that
            # registered no control tokens reports 0, and every byte-arithmetic
            # site downstream (space patcher, embedding tables) reads it from
            # the config rather than importing a constant.
            from praxis.operators import check_tokenizer

            check_tokenizer(config_kwargs.get("operators"), tokenizer)
            byte_offset = getattr(tokenizer, "byte_offset", None)
            if isinstance(byte_offset, int) and "byte_offset" in valid_config_params:
                config_kwargs["byte_offset"] = byte_offset

                # vocab_size means "representational width." An encoder that owns
                # its embeddings (CALM) represents the byte vocab directly, so
                # report that; external-hash encoders (byte-latent) keep the
                # bucket count. Keyed on the encoder, since byte_vocab exists for
                # any byte tokenizer.
                if _encoder_owns_embeddings(getattr(args, "encoder_type", None)):
                    config_kwargs["vocab_size"] = byte_vocab
                    if args is not None:
                        setattr(args, "vocab_size", byte_vocab)

        # Warmup horizon + accumulation factor, derived once here so the LR
        # schedule (main.py) and the encoder share one definition. Mirrors the
        # accumulate_grad_batches formula in trainers/runtime.py.
        batch_size = getattr(args, "batch_size", 1) or 1
        target_batch_size = getattr(args, "target_batch_size", None) or batch_size
        config_kwargs["grad_accumulation"] = (
            1
            if batch_size >= target_batch_size
            else -(-target_batch_size // batch_size)
        )
        # User-provided warmup (CLI flag or experiment yml) wins; the
        # batch-derived horizon is only the default.
        user_warmup = getattr(args, "warmup_steps", None)
        config_kwargs["warmup_steps"] = (
            int(user_warmup) if user_warmup else target_batch_size * 4
        )

        # Handle optimizer configuration
        if hasattr(args, "optimizer") and args.optimizer:
            from praxis.optimization import (
                get_optimizer_profile,
                wrappers_disable_schedule,
            )

            wrappers = list(getattr(args, "optimizer_wrappers", None) or [])

            # Schedule-free-family wrappers (and --fixed-schedule) run with no
            # LR schedule.
            disable_schedule = any(
                [
                    getattr(args, "fixed_schedule", False),
                    wrappers_disable_schedule(wrappers),
                ]
            )

            optimizer_config, _ = get_optimizer_profile(
                args.optimizer,
                disable_schedule,
                overrides=getattr(args, "optimizer_overrides", None),
            )

            if "optimizer_config" in valid_config_params:
                config_kwargs["optimizer_config"] = optimizer_config

            if "optimizer_wrappers" in valid_config_params:
                config_kwargs["optimizer_wrappers"] = wrappers

        # Filter out any kwargs that aren't valid for PraxisConfig
        filtered_kwargs = {
            k: v for k, v in config_kwargs.items() if k in valid_config_params
        }

        # Merge experimental kwargs (from experiment files)
        # These will be caught by PraxisConfig's **kwargs and passed through
        all_kwargs = {**filtered_kwargs, **experimental_kwargs}

        config = PraxisConfig(**all_kwargs)

        # The selected attention mechanism gets the last word on the fields
        # that describe it. Almost all of them build exactly what was asked
        # for and this changes nothing; the ones that don't (arc_single fixes
        # its head count at 1 and reads num_heads as the head's width) would
        # otherwise leave config.json, the blueprint tab and every module that
        # reads config.num_heads describing a model nobody built. ``args`` is
        # passed so the correction reaches the Arguments card too, which
        # serializes the namespace rather than the config.
        from praxis.attention import patch_attention_config

        patch_attention_config(config, args)

        return config
