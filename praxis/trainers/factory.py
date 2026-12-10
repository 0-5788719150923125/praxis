"""Factory functions for creating trainer components."""

import logging
from typing import Any, Dict

from praxis import registry

from .capabilities import get_trainer_capabilities


def disable_warnings() -> None:
    """Silence library warnings that a training run cannot act on."""
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning)

    # Disable logging warnings
    logging.getLogger("pytorch").setLevel(logging.ERROR)
    logging.getLogger("transformers").setLevel(logging.ERROR)


def create_trainer_with_module(
    trainer_type: str,
    model: Any,
    optimizer: Any = None,
    scheduler: Any = None,
    hparams: Dict[str, Any] = None,
    tokenizer: Any = None,
    cache_dir: str = None,
    ckpt_path: str = None,
    trainer_params: Dict[str, Any] = None,
    **kwargs,
) -> tuple[Any, Any]:
    """Create a trainer and the object its ``fit`` receives.

    Args:
        trainer_type: Type of trainer to create
        model: The model to train
        optimizer: Optimizer instance
        scheduler: Learning rate scheduler
        hparams: Hyperparameters dict
        tokenizer: Tokenizer instance
        cache_dir: Cache directory for checkpoints
        ckpt_path: Checkpoint path to resume from
        trainer_params: Keyword arguments for the training loop
        **kwargs: Additional arguments

    Returns:
        Tuple of (trainer, training_module) where training_module is what gets passed to fit()
    """
    from praxis.trainers.trainer import Trainer

    if trainer_type not in registry.namespace("trainers"):
        raise ValueError(
            f"Unknown trainer type '{trainer_type}'. Available trainers: {list(registry.namespace("trainers").keys())}"
        )

    trainer_class = registry.lookup("trainers", trainer_type)
    # Handle lazy loading functions
    if callable(trainer_class) and not isinstance(trainer_class, type):
        trainer_class = trainer_class()  # Call the lazy loader
    print(f"[TRAINER] Using {trainer_type} trainer: {trainer_class.__name__}")

    # Handle different trainer types based on capabilities
    capabilities = get_trainer_capabilities(trainer_type)

    if trainer_type == "backpropagation":
        from praxis.trainers.backpropagation import BackpropagationTrainer

        # Tokenizer-driven gate for byte-token-specific behavior; callers
        # may pass it explicitly, otherwise default to False (the trainer
        # itself does not derive from the encoder anymore).
        byte_level = bool(kwargs.get("byte_level", False))

        module = BackpropagationTrainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            hparams=hparams or {},
            tokenizer=tokenizer,
            byte_level=byte_level,
        )

        return Trainer(**(trainer_params or {})), module

    elif trainer_type in ("mono_forward", "mono_forward_ray"):
        # Both Mono-Forward profiles share the same factory contract:
        # they ARE the trainer (not a module driven by ``Trainer``), they
        # read what they need from ``trainer_params``, and they silently
        # ignore the loop's other keys (precision, callbacks, etc.). The only thing that
        # changes between the profiles is which trainer class
        # the ``trainers`` registry resolved to above.
        merged: Dict[str, Any] = dict(trainer_params or {})
        merged["cache_dir"] = cache_dir
        if tokenizer is not None:
            merged["tokenizer"] = tokenizer
        for key, value in kwargs.items():
            if value is not None:
                merged[key] = value

        trainer = trainer_class(**merged)
        # Return the raw PraxisForCausalLM as the training module - the
        # MonoForwardTrainer's ``fit`` method reaches into
        # ``model.decoder.locals``, ``model.embeds``, and ``model.classifier``
        # directly, so it wants the unwrapped model, not a training module
        # around it.
        return trainer, model

    else:
        # Standard trainer initialization
        trainer = trainer_class(**(trainer_params or {}))
        return trainer, model
