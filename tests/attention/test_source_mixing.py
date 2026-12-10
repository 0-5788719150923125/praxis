"""Tests for praxis/attention/source_mixing.py: keys and values from a learned mix
of several states, and the ``loop_history`` profile on an equilibrium loop."""

import pytest
import torch

from praxis import PraxisConfig, registry
from praxis.attention.source_mixing import (
    KVSourceMixing,
    LoopHistoryMixing,
    mixing_layers,
    sources_swapped,
)
from praxis.containers import LossContainer


def _config(**overrides):
    fields = dict(
        hidden_size=32,
        embed_size=32,
        num_heads=4,
        depth=8,
        num_layers=1,
        decoder_type="sequential",
        block_type="transformer",
        attention_type="self_attention",
        halting_type="equilibrium",
        kv_mixing="loop_history",
    )
    fields.update(overrides)
    return PraxisConfig(**fields)


def _decoder(**overrides):
    torch.manual_seed(0)
    return registry.lookup("decoders", "sequential")(_config(**overrides))


def _mixers(decoder):
    return list(mixing_layers(decoder))


def _perturb(decoder, scale=0.5):
    with torch.no_grad():
        for m in _mixers(decoder):
            m.router.weight.normal_(0.0, scale / m.router.weight.shape[1] ** 0.5)
            m.router.bias.add_(torch.randn_like(m.router.bias) * scale)


def _run(decoder, x):
    return decoder(x, losses=LossContainer())[0]


def test_the_mix_starts_as_plain_attention():
    mixed, plain = _decoder(), _decoder(kv_mixing="none")
    missing, unexpected = plain.load_state_dict(mixed.state_dict(), strict=False)
    assert not missing and unexpected and all("kv_mixing" in k for k in unexpected)
    mixed.eval(), plain.eval()
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        torch.manual_seed(1)
        a = _run(mixed, x)
        torch.manual_seed(1)
        b = _run(plain, x)
    assert torch.allclose(a, b, atol=1e-6)


def test_each_loop_reads_its_own_last_two_inputs_detached():
    decoder = _decoder()
    (mixer,) = _mixers(decoder)
    seen = []
    original = LoopHistoryMixing.select

    def spy(self, current):
        others = original(self, current)
        seen.append((current.detach().clone(), [o for o in others]))
        return others

    LoopHistoryMixing.select = spy
    try:
        decoder.train()
        _run(decoder, torch.randn(2, 5, 32))
    finally:
        LoopHistoryMixing.select = original
    # The solve and its tighter continuation share one history; the probe's
    # warm solve starts over, empty.
    restarts = [i for i, (_, others) in enumerate(seen) if others == [None, None]]
    assert restarts[0] == 0 and len(restarts) == 3
    solve = seen[: restarts[1]]
    assert len(solve) >= 3
    assert solve[1][1][1] is None and torch.equal(solve[1][1][0], solve[0][0])
    for (_, others), (prev, _), (prev2, _) in zip(solve[2:], solve[1:], solve):
        assert torch.equal(others[0], prev) and torch.equal(others[1], prev2)
        assert not others[0].requires_grad and not others[1].requires_grad
    assert len(mixer.bank.of(mixer)) <= 2


def test_the_router_trains_through_the_last_loop():
    decoder = _decoder()
    _perturb(decoder)
    decoder.train()
    x = torch.randn(2, 5, 32, requires_grad=True)
    _run(decoder, x).mean().backward()
    (mixer,) = _mixers(decoder)
    assert mixer.router.weight.grad is not None
    assert mixer.router.weight.grad.abs().sum() > 0
    assert x.grad is not None


def test_history_changes_the_answer_and_the_swap_removes_it():
    decoder = _decoder()
    decoder.eval()
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        torch.manual_seed(1)
        start = _run(decoder, x)
        with sources_swapped(decoder) as any_mixing:
            torch.manual_seed(1)
            swapped_at_init = _run(decoder, x)
        assert any_mixing
        assert torch.allclose(start, swapped_at_init, atol=1e-6)
        _perturb(decoder)
        torch.manual_seed(1)
        mixed = _run(decoder, x)
        with sources_swapped(decoder):
            torch.manual_seed(1)
            swapped = _run(decoder, x)
    assert not torch.allclose(mixed, swapped, atol=1e-4)


def test_every_solve_starts_with_an_empty_bank():
    decoder = _decoder()
    (mixer,) = _mixers(decoder)
    decoder.train()
    _run(decoder, torch.randn(2, 5, 32))
    first = mixer.bank
    assert first.of(mixer)
    _run(decoder, torch.randn(2, 5, 32))
    assert mixer.bank is not first


def test_the_probe_restarts_history_and_solves_tighter():
    decoder = _decoder()
    decoder.train()
    banks = []
    original = decoder.halting.probe

    def spy(hidden_states, step, restart=None):
        def tracked():
            restart()
            banks.append(_mixers(decoder)[0].bank)

        return original(hidden_states, step, tracked)

    decoder.halting.probe = spy
    _run(decoder, torch.randn(2, 5, 32))  # the first training forward probes
    assert len(banks) == 2 and banks[0] is not banks[1]
    metrics = decoder.halting.get_metrics()
    assert "halting/train_tight_gap" in metrics
    assert "halting/train_tight_loops" in metrics


def test_mixing_refuses_an_attention_that_never_mixes():
    with pytest.raises(ValueError, match="kv-mixing"):
        _decoder(attention_type="gated_delta")


def test_every_reading_has_a_card():
    decoder = _decoder()
    decoder.train()
    _run(decoder, torch.randn(2, 5, 32))
    (mixer,) = _mixers(decoder)
    readings = mixer.training_metrics()
    assert readings and set(readings) == set(mixer.metric_descriptions)
    assert readings["source_mixing_weight0_k"] == pytest.approx(1.0)
    assert readings["source_mixing_weight2_v"] == pytest.approx(0.0)
    assert readings["source_mixing_other_k"] == pytest.approx(0.0)
    assert readings["source_mixing_shift_v"] == pytest.approx(0.0, abs=1e-5)
    labels = {
        d["chart"]["series_label"]
        for k, d in mixer.metric_descriptions.items()
        if k.startswith("source_mixing_weight")
    }
    assert labels == {"this loop", "1 loop back", "2 loops back"}


def test_the_dashboard_finds_every_logged_reading():
    """The Dynamics manifest is built from descriptions, so a logged key with
    no card is dropped; every reading the walk logs must have one, and long
    descriptions built at runtime escape the static length scan."""
    from praxis.metrics.descriptions import get_metric_descriptions
    from praxis.metrics.specialization import collect_attention_metrics

    decoder = _decoder()
    decoder.train()
    _run(decoder, torch.randn(2, 5, 32))
    logged = {k for k in collect_attention_metrics(decoder) if k.startswith("source_mixing")}
    cards = get_metric_descriptions(decoder)
    assert logged and logged <= set(cards)
    assert all(len(cards[k]["description"]) <= 180 for k in logged)
    assert cards["source_mixing_weight1_k"]["caller"]


def test_probe_and_validation_solves_leave_the_training_reading():
    decoder = _decoder()
    decoder.train()
    _run(decoder, torch.randn(2, 5, 32))
    (mixer,) = _mixers(decoder)
    trained = mixer.training_metrics()
    _perturb(decoder)
    with torch.no_grad():
        _run(decoder, torch.randn(2, 5, 32))
    decoder.eval()
    _run(decoder, torch.randn(2, 5, 32))
    assert mixer.training_metrics() == trained
