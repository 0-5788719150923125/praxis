"""Tests for praxis/trainers/setup.py: the model-info panel."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from praxis.trainers.setup import build_model_info


def _info(encoder):
    cfg = MagicMock(vocab_size=16384)
    bundle = MagicMock(model=SimpleNamespace(encoder=encoder))
    return build_model_info(
        cfg,
        SimpleNamespace(
            encoder_type=None, depth=1, num_layers=1, hidden_size=8, embed_size=8
        ),
        bundle,
        MagicMock(),
    )


def test_vocab_size_is_the_width_the_encoder_scores():
    encoder = SimpleNamespace(output_vocab_size=256, info_overrides=dict)
    assert _info(encoder)["vocab_size"] == 256


def test_vocab_size_is_the_configured_one_without_an_encoder_vocab():
    assert _info(None)["vocab_size"] == 16384
    assert _info(SimpleNamespace(info_overrides=dict))["vocab_size"] == 16384
