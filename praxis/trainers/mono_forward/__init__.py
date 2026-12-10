"""Mono-Forward: each layer trains locally against its own projection matrix.

``MonoForwardTrainer`` is a training module for the shared loop; see
:mod:`praxis.trainers.mono_forward.module`. ``MonoForwardLM`` is the face that
decodes and evaluates through the route it trains.
"""

from praxis.trainers.mono_forward.hf_model import MonoForwardLM, inference_model
from praxis.trainers.mono_forward.module import (
    MonoForwardTrainer,
    attach_layer_projections,
)
from praxis.trainers.mono_forward.projection import ProjectionMatrix

__all__ = [
    "MonoForwardLM",
    "MonoForwardTrainer",
    "ProjectionMatrix",
    "attach_layer_projections",
    "inference_model",
]
