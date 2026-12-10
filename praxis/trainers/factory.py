"""Factory functions for creating trainer components."""

import logging
from typing import Any, Dict

from praxis import registry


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

    # Every trainer is a training module the shared loop drives.
    module = trainer_class(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        hparams=hparams or {},
        tokenizer=tokenizer,
        byte_level=bool(kwargs.get("byte_level", False)),
    )
    return Trainer(**(trainer_params or {})), module
