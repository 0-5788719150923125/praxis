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
from praxis.trainers.ray_support import ensure_ray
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


# Both Mono-Forward trainers are lazy-loaded so selecting ``backpropagation``
# doesn't import the Mono-Forward package or its (Ray-backed) worker runtime;
# ``mono_forward_ray`` additionally defers ``import ray`` until ``fit()`` so the
# in-process profile loads on Python builds where Ray has no wheels.
def _get_mono_forward_inprocess_trainer():
    """Lazy load the in-process Mono-Forward trainer."""
    from praxis.trainers.mono_forward import InProcessMonoForwardTrainer

    return InProcessMonoForwardTrainer


def _get_mono_forward_ray_trainer():
    """Lazy load the Ray-backed Mono-Forward trainer."""
    from praxis.trainers.mono_forward import MonoForwardTrainer

    return MonoForwardTrainer


registry.declare(
    "trainers",
    title="Trainers",
    doc=(
        (
            "The training loop that updates the model. ``backpropagation`` is standard "
            "gradient descent. The Mono-Forward profiles share one training math - each "
            "layer trains locally against a per-layer projection matrix, with O(1) "
            "activation memory in depth - and differ only in worker backend."
        )
    ),
    entries={
        "backpropagation": BackpropagationTrainer,
        "mono_forward": Entry(
            _get_mono_forward_inprocess_trainer,
            (
                "Mono-Forward in process: every layer runs in the driver process under "
                "one CUDA context, on a single host. The default Mono-Forward profile, "
                "with no Ray dependency and low VRAM overhead, for iterating on very "
                "deep models on one GPU."
            ),
        ),
        "mono_forward_ray": Entry(
            _get_mono_forward_ray_trainer,
            (
                "Mono-Forward with one Ray actor per layer. Multi-host capable, but "
                "each actor pays roughly 300-500 MB of CUDA context, so it is the "
                "profile for runs that need multiple machines."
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
    "ensure_ray",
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
