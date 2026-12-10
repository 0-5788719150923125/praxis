"""What each trainer supports, so callers ask instead of naming trainer types."""

from dataclasses import dataclass
from typing import Dict


@dataclass
class TrainerCapabilities:
    """The features a trainer type supports."""

    # Global-norm clipping; it would couple layers that train independently.
    supports_gradient_clipping: bool = True
    # Whether a governor may change the accumulation factor mid-run.
    supports_accumulation_schedule: bool = True
    # Whether the module trains the model's own forward, so probes that
    # perturb the weights and re-score that forward read what was trained.
    trains_model_forward: bool = True


TRAINER_CAPABILITIES: Dict[str, TrainerCapabilities] = {
    "backpropagation": TrainerCapabilities(),
    "mono_forward": TrainerCapabilities(
        supports_gradient_clipping=False,
        trains_model_forward=False,
    ),
    "default": TrainerCapabilities(),
}


def get_trainer_capabilities(trainer_type: str) -> TrainerCapabilities:
    """The capabilities of ``trainer_type``, or the defaults for an unknown one."""
    return TRAINER_CAPABILITIES.get(trainer_type, TRAINER_CAPABILITIES["default"])
