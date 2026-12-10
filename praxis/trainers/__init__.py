"""Trainer modules for Praxis."""

from praxis import registry
from praxis.registry import Entry
from praxis.trainers.backpropagation import BackpropagationTrainer
from praxis.trainers.compile import try_compile
from praxis.trainers.factory import create_trainer_with_module, disable_warnings
from praxis.trainers.precision import (
    DEFAULT_PRECISION,
    PrecisionProfile,
    apply_precision,
    canonical_precision,
    cast_module,
    resolve_precision,
)
from praxis.trainers.runtime import (
    assemble_trainer,
    print_training_banner,
    resolve_training_logger,
    run_training,
    serve_model,
)
from praxis.trainers.seed import reset_seed, seed_everything
from praxis.trainers.setup import (
    ModelBundle,
    assemble_model,
    build_model_info,
    configure_torch_precision,
    register_praxis_models,
    setup_environment,
)
from praxis.trainers.strategy import SingleDeviceStrategy
from praxis.trainers.trainer import Trainer


# Lazy, so selecting ``backpropagation`` never imports the Mono-Forward package.
def _get_mono_forward_trainer():
    """Lazy load the Mono-Forward training module."""
    from praxis.trainers.mono_forward import MonoForwardTrainer

    return MonoForwardTrainer


registry.declare(
    "trainers",
    title="Trainers",
    doc=(
        (
            "The training loop that updates the model. ``backpropagation`` is standard "
            "gradient descent. ``mono_forward`` trains each layer locally against "
            "its own projection matrix, with activation memory constant in depth."
        )
    ),
    entries={
        "backpropagation": BackpropagationTrainer,
        "mono_forward": Entry(
            _get_mono_forward_trainer,
            (
                "Mono-Forward: every layer trains against its own projection matrix "
                "on the next-token objective, its input detached, so no gradient "
                "crosses a layer boundary. Each layer owns an optimizer and updates "
                "the moment its loss is backpropagated, before its output goes to "
                "the next layer; activation memory is constant in depth. Runs on the "
                "shared training loop, with every callback and DDP."
            ),
        ),
    },
)

__all__ = [
    # Utilities
    "seed_everything",
    "reset_seed",
    "try_compile",
    # Run setup / lifecycle
    "setup_environment",
    "register_praxis_models",
    "configure_torch_precision",
    "DEFAULT_PRECISION",
    "PrecisionProfile",
    "apply_precision",
    "canonical_precision",
    "cast_module",
    "resolve_precision",
    "assemble_model",
    "build_model_info",
    "ModelBundle",
    "assemble_trainer",
    "resolve_training_logger",
    "print_training_banner",
    "run_training",
    "serve_model",
    # Training loop
    "BackpropagationTrainer",
    "SingleDeviceStrategy",
    "Trainer",
    "create_trainer_with_module",
    "disable_warnings",
]
