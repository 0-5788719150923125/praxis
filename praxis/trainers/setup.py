"""Process/environment bootstrap and model assembly for a training run."""

import logging
import os
import sys
import warnings
from dataclasses import dataclass
from typing import Any, Dict

from praxis import registry


def configure_torch_precision(precision: str = None, device: str = "cpu"):
    """Resolve the run's precision profile and install its process-wide half.

    Returns the profile so the caller can hand it to the model and the trainer;
    everything after this point reads the profile, not the flag."""
    from praxis.trainers.precision import apply_precision, resolve_precision

    profile = resolve_precision(precision, device)
    apply_precision(profile)
    return profile


def register_praxis_models():
    """Register Praxis config/model classes with the transformers Auto APIs."""
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM
    from transformers.models.auto.modeling_auto import (
        MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
    )

    from praxis import PraxisConfig, PraxisForCausalLM, PraxisModel

    AutoConfig.register("praxis", PraxisConfig)
    AutoModel.register(PraxisConfig, PraxisModel)
    AutoModelForCausalLM.register(PraxisConfig, PraxisForCausalLM)
    MODEL_FOR_CAUSAL_LM_MAPPING_NAMES["praxis"] = "PraxisForCausalLM"


def setup_environment(
    no_docs: bool = False, precision: str = None, device: str = "cpu"
):
    """Set up warnings, env vars, docs, and model registration for a run."""
    from praxis.trainers.factory import disable_warnings
    from praxis.utils import check_for_updates

    sys.dont_write_bytecode = True
    configure_torch_precision(precision, device)
    check_for_updates()

    # Every rank of a multi-process run re-enters here; one writes the docs.
    if not no_docs and int(os.environ.get("LOCAL_RANK", 0) or 0) == 0:
        try:
            from praxis.docs import regenerate_docs

            regenerate_docs()
        except Exception as e:
            print(f"[DOCS] Skipped auto-regeneration: {e}")

    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    disable_warnings()
    logging.getLogger("pytorch").setLevel(logging.ERROR)

    # Silence HTTP-download / compile chatter that otherwise buries the CLI.
    from praxis.utils.log_noise import quiet_noisy_loggers

    quiet_noisy_loggers()

    ignored_warnings = [
        ".*Checkpoint directory.*exists and is not empty*",
        ".*JAX is multithreaded, so this will likely lead to a deadlock*",
        ".*Total length of `list` across ranks is zero.*",
    ]
    for pattern in ignored_warnings:
        warnings.filterwarnings("ignore", pattern)

    register_praxis_models()


@dataclass
class ModelBundle:
    """The instantiated model and the values derived alongside it."""

    model: Any
    hparams: Dict[str, Any]
    optimizer_config: Dict[str, Any]
    disable_schedule: bool
    total_params: int
    num_params: str


def _materialized_numel(model) -> int:
    """Trainable parameter count, skipping anything still lazy."""
    from torch.nn.parameter import UninitializedParameter

    seen: set = set()
    total = 0
    for param in model.parameters():
        if isinstance(param, UninitializedParameter) or id(param) in seen:
            continue
        seen.add(id(param))
        total += param.numel()
    return total


def assemble_model(cfg, config) -> ModelBundle:
    """Resolve the optimizer profile, build hparams, instantiate the model."""
    from transformers import AutoModelForCausalLM

    from praxis.optimization import get_optimizer_profile, wrappers_disable_schedule
    from praxis.trainers.precision import cast_module, init_context
    from praxis.transforms import apply_transform
    from praxis.utils import initialize_lazy_modules

    optimizer_config, disable_schedule_from_optimizer = get_optimizer_profile(
        cfg.optimizer,
        any([cfg.fixed_schedule, wrappers_disable_schedule(cfg.optimizer_wrappers)]),
        overrides=cfg.optimizer_overrides,
    )
    disable_schedule = cfg.disable_schedule or disable_schedule_from_optimizer

    config.optimizer_config = optimizer_config
    config.optimizer_wrappers = list(cfg.optimizer_wrappers)

    # The flag may have been an alias ("bf16") or a level this device cannot
    # run; the config records what the model was actually built in, since that
    # is what a reloaded checkpoint has to match.
    profile = cfg.precision_profile
    config.precision = profile.name

    from praxis.data.datasets.manager import SEQUENCE_MULTIPLIER_TIERS

    # Spread config first; explicit params override any duplicates.
    hparams = {
        **config.to_dict(),
        "batch_size": cfg.batch_size,
        "target_batch_size": cfg.target_batch_size,
        "block_size": cfg.block_size,
        "sequence_multiplier_tiers": SEQUENCE_MULTIPLIER_TIERS,
        "device": cfg.device,
        "trainer_type": cfg.trainer_type,
        "no_compile": cfg.no_compile,
        "precision": profile.name,
    }

    # Build under the run's dtype, then cast what the default dtype didn't
    # reach - buffers registered from an explicit `dtype=torch.float32`,
    # submodules that hardcode one. Doing it here, before the optimizer exists,
    # means the optimizer is constructed against the dtype the model will
    # actually train in.
    #
    # The cast has to happen BEFORE initialize_lazy_modules, which runs a dummy
    # forward: a model half in the profile's dtype and half in fp32 will fault
    # on the first op that mixes them. It runs again afterwards because that
    # forward is what materializes the lazy modules, and they are built under
    # the same mixed rules.
    with init_context(profile):
        model = (
            _load_foreign(cfg, config, profile)
            if cfg.model_name
            else AutoModelForCausalLM.from_config(config)
        )
        # Ghosting rebinds submodules, so it runs BEFORE the dtype cast and
        # before the lazy-init forward: the wrappers must be the modules those
        # two passes actually see, or the derived weight is left in the build
        # dtype while everything around it moved.
        # Measured on BOTH sides of the pass. Lazy parameters (the Servant
        # activations) have no shape until the dummy forward below, so they are
        # excluded from both counts rather than counted as zero.
        _pre_ghost = _materialized_numel(model)
        ghost_stats = apply_transform(model, getattr(config, "transform_type", "none"))
        if ghost_stats.targets:
            print(ghost_stats.describe(_pre_ghost, _materialized_numel(model)))
        if cfg.trainer_type == "mono_forward":
            from praxis.trainers.mono_forward import attach_layer_projections

            # Before the optimizer exists, so the projections train with it.
            attach_layer_projections(model)
        model = cast_module(model, profile)
        initialize_lazy_modules(model, cfg.device)
        model = cast_module(model, profile)

    total_params = sum(p.numel() for p in model.parameters())
    num_params = f"{total_params / 10**6:.2f}M"
    hparams["num_params"] = num_params

    return ModelBundle(
        model=model,
        hparams=hparams,
        optimizer_config=optimizer_config,
        disable_schedule=disable_schedule,
        total_params=total_params,
        num_params=num_params,
    )


def _load_foreign(cfg, config, profile):
    """Load ``--model-name`` and reconcile the run config against it.

    The loaded checkpoint is authoritative about itself. Its vocabulary,
    positional capacity and width overwrite whatever the CLI inferred, because
    every one of those was derived from Praxis defaults or from a tokenizer that
    is now the model's own - and the criterion, the optimizer's vocab-facing
    split and the data pipeline all read them back off this config.
    """
    from praxis.models import load_foreign_model
    from praxis.models.peft import apply_peft, ensure_peft, peft_summary

    ensure_peft(cfg.peft_type)

    model_kwargs = dict(cfg.model_kwargs)
    # The run's precision, unless the caller named a dtype themselves. Loading
    # in the run's dtype avoids materializing the checkpoint twice.
    if profile.torch_dtype is not None:
        model_kwargs.setdefault("dtype", profile.torch_dtype)

    model = load_foreign_model(
        cfg.model_name,
        config,
        task=cfg.model_task,
        revision=cfg.model_revision,
        model_kwargs=model_kwargs,
    )

    # The checkpoint is authoritative about itself, and says so through the
    # wrapper rather than through a list kept here - see
    # ForeignModel.CONFIG_OVERRIDES.
    applied = model.reconcile_praxis_config(config)
    if applied:
        print(
            "[MODEL] Reconciled from the checkpoint: "
            + ", ".join(f"{k}={v}" for k, v in sorted(applied.items()))
        )
    config.model_name = cfg.model_name
    config.model_revision = cfg.model_revision
    # RunConfig carries its own copy, read by the model-info panel and the data
    # pipeline, and it was resolved before the checkpoint was on disk.
    cfg.vocab_size = config.vocab_size

    if cfg.peft_type:
        apply_peft(model, cfg.peft_type)
        print(peft_summary(model))
    return model


def _encoder_patch_size(encoder_type) -> int:
    """Tokens-per-latent (K) for patch-compressing encoders (CALM); 1 otherwise.
    The Terminal seeds a full patch so the first conditioning patch is real, not
    mostly pad (see praxis.inference.streaming.random_text_seed)."""
    import functools

    f = registry.namespace("encoders").get(encoder_type)
    while isinstance(f, functools.partial):
        if "chunk_size" in f.keywords:
            return int(f.keywords["chunk_size"])
        f = f.func
    return 1


def build_model_info(cfg, config, bundle, run) -> Dict[str, Any]:
    """Build the model_info dict shown by TerminalInterface and the trainer."""
    from praxis.environments import EnvironmentFeatures

    info = {
        "patch_size": _encoder_patch_size(getattr(config, "encoder_type", None)),
        "optimizer_config": bundle.optimizer_config,
        "strategy": cfg.strategy,
        "rl_type": cfg.rl_type,
        "vocab_size": cfg.vocab_size,
        "depth": config.depth,
        "num_layers": config.num_layers,
        "hidden_size": config.hidden_size,
        "embed_size": config.embed_size,
        "dropout": cfg.dropout,
        "dev": EnvironmentFeatures.get_active_environment() == "dev",
        "seed": cfg.seed,
        "truncated_hash": run.truncated_hash,
        "total_params": bundle.total_params,
        "batch_size": cfg.batch_size,
        "target_batch_size": cfg.target_batch_size,
    }

    # Let the encoder amend its own stats: an encoder knows which of these
    # fields actually describe it and can correct a value or drop one that
    # doesn't (e.g. CALM hides embed_size). Doing this once here - the single
    # payload both the CLI dashboard and the web stream consume - keeps the two
    # surfaces from drifting.
    encoder = getattr(bundle.model, "encoder", None)
    if encoder:
        # A byte tokenizer echoes --vocab-size back, so cfg.vocab_size can name a
        # number nothing is built at; the encoder knows what its scorer targets.
        info["vocab_size"] = getattr(encoder, "output_vocab_size", cfg.vocab_size)
        for key, value in encoder.info_overrides().items():
            if value is None:
                info.pop(key, None)
            else:
                info[key] = value

    return info
