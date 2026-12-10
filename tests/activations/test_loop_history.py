"""Tests for praxis/activations/loop_history.py: an activation that reads each
unit's move since the previous loop of a solve."""

import pytest
import torch
from torch import nn

from praxis.activations import build_activation, harmonic_spectrum
from praxis.activations.loop_history import (
    LoopHistoryActivation,
    begin_solve,
    history_layers,
    history_swapped,
)

SPEC = {"type": "loop_history", "values": ["tanh"]}


def _tracked(spec=SPEC, alpha=None, width=8):
    act = build_activation(spec)
    act.track()
    act(torch.zeros(1, width))  # materialize
    act.begin_solve()
    if alpha is not None:
        with torch.no_grad():
            act.alpha.fill_(alpha)
    return act


def test_untracked_is_the_wrapped_activation_and_holds_no_parameter():
    act = build_activation(SPEC)
    assert isinstance(act, LoopHistoryActivation) and not act.tracked
    a, b = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
    assert torch.equal(act(a), torch.tanh(a))
    assert torch.equal(act(b), torch.tanh(b))
    assert list(act.parameters()) == [] and act.training_metrics() == {}


def test_zero_alpha_is_the_wrapped_activation_at_every_loop():
    act = _tracked()
    assert act.alpha.shape == (8,) and not act.alpha.any()
    for _ in range(4):
        a = torch.randn(2, 3, 8)
        assert torch.equal(act(a), torch.tanh(a))


def test_the_read_is_alpha_times_the_move_since_the_previous_loop():
    act = _tracked(alpha=0.5)
    a0, a1, a2 = (torch.randn(2, 3, 8) for _ in range(3))
    assert torch.equal(act(a0), torch.tanh(a0))  # nothing to read yet
    assert torch.allclose(act(a1), torch.tanh(a1 + 0.5 * (a1 - a0)))
    assert torch.allclose(act(a2), torch.tanh(a2 + 0.5 * (a2 - a1)))


def test_the_read_vanishes_at_a_fixed_point():
    act = _tracked(alpha=3.0)
    a = torch.randn(2, 3, 8)
    act(a)
    assert torch.equal(act(a), torch.tanh(a))


def test_a_new_solve_or_a_new_shape_reads_nothing():
    act = _tracked(alpha=0.5)
    a0, a1 = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
    act(a0)
    begin_solve([act])
    assert torch.equal(act(a1), torch.tanh(a1))
    shorter = torch.randn(2, 2, 8)
    assert torch.equal(act(shorter), torch.tanh(shorter))


def test_alpha_gets_gradient_and_the_previous_loop_does_not():
    act = _tracked()
    a0 = torch.randn(2, 3, 8, requires_grad=True)
    a1 = torch.randn(2, 3, 8, requires_grad=True)
    act(a0)
    act(a1).sum().backward()
    assert act.alpha.grad is not None and act.alpha.grad.abs().sum() > 0
    assert a0.grad is None and a1.grad is not None


def test_swapped_reads_nothing_and_restores():
    act = _tracked(alpha=0.5)
    root = nn.Sequential(act)
    a0, a1 = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
    act(a0)
    with history_swapped(root) as any_tracked:
        assert any_tracked
        assert torch.equal(act(a1), torch.tanh(a1))
    assert not act.swapped
    with history_swapped(nn.Sequential(build_activation(SPEC))) as any_tracked:
        assert not any_tracked


def test_metrics_wait_for_the_first_read():
    act = _tracked(alpha=0.5).train()
    assert act.training_metrics() == {}
    a0 = torch.randn(2, 3, 8)
    act(a0)
    act(a0 + 0.1)
    metrics = act.training_metrics()
    assert metrics["loop_history_alpha"] == pytest.approx(0.5)
    assert metrics["loop_history_pushing"] == 1.0
    assert metrics["loop_history_shift"] == pytest.approx(
        0.5 * metrics["loop_history_move"]
    )
    assert set(metrics) == set(LoopHistoryActivation.metric_descriptions)


def test_a_lazy_wrapped_activation_and_a_nested_spec_build():
    act = _tracked({"type": "loop_history", "values": ["serpent"]})
    assert harmonic_spectrum(act) is not None
    nested = build_activation(
        {"type": "loop_history", "values": [{"type": "mix", "values": ["gelu", "tanh"]}]}
    )
    assert nested(torch.randn(2, 8)).shape == (2, 8)
    with pytest.raises(ValueError, match="exactly one value"):
        build_activation({"type": "loop_history", "values": ["gelu", "tanh"]})


def test_state_dict_round_trips_into_an_unmaterialized_wrapper():
    act = _tracked(alpha=0.25)
    fresh = build_activation(SPEC)
    fresh.track()
    fresh.load_state_dict(act.state_dict())
    assert torch.equal(fresh.alpha, act.alpha)
    assert list(history_layers(nn.Sequential(fresh))) == [fresh]


# -- inside the decoder's loop ---------------------------------------------

from praxis import PraxisConfig, registry  # noqa: E402
from praxis.containers import LossContainer  # noqa: E402


def _decoder(**overrides):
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
        expert="mlp",
        activation={"type": "loop_history", "values": ["serpent"]},
    )
    fields.update(overrides)
    torch.manual_seed(0)
    return registry.lookup("decoders", "sequential")(PraxisConfig(**fields))


def _run(decoder, x):
    return decoder(x, losses=LossContainer())[0]


def _perturb(decoder, scale=0.5):
    with torch.no_grad():
        for layer in history_layers(decoder):
            layer.alpha.normal_(0.0, scale)


def test_the_decoder_tracks_the_wrappers_in_its_loop():
    decoder = _decoder()
    layers = list(history_layers(decoder))
    assert layers and all(layer.tracked for layer in layers)
    _run(decoder, torch.randn(2, 6, 32))
    assert all(layer.alpha.shape == (128,) for layer in layers)


def test_the_model_starts_as_the_one_without_the_read():
    read, plain = _decoder(), _decoder(activation="serpent")
    x = torch.randn(2, 6, 32)
    read.eval(), plain.eval()
    with torch.no_grad():
        _run(read, x), _run(plain, x)  # materialize the lazy parameters
    # The read adds one weight vector per wrapper and nothing else.
    renamed = {
        k.replace(".inner.", "."): v
        for k, v in read.state_dict().items()
        if not k.endswith(".alpha")
    }
    plain.load_state_dict(renamed)
    with torch.no_grad():
        a, b = _run(read, x), _run(plain, x)
    assert torch.allclose(a, b, atol=1e-6)


def test_alpha_trains_through_the_last_loop():
    decoder = _decoder()
    decoder.train()
    x = torch.randn(2, 5, 32, requires_grad=True)
    _run(decoder, x).mean().backward()
    grads = [layer.alpha.grad for layer in history_layers(decoder)]
    assert all(g is not None and g.abs().sum() > 0 for g in grads)
    assert x.grad is not None


def test_history_changes_the_answer_and_the_swap_removes_it():
    decoder = _decoder()
    decoder.eval()
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        start = _run(decoder, x)
        with history_swapped(decoder) as any_tracked:
            swapped_at_init = _run(decoder, x)
        assert any_tracked and torch.allclose(start, swapped_at_init, atol=1e-6)
        _perturb(decoder)
        read = _run(decoder, x)
        with history_swapped(decoder):
            swapped = _run(decoder, x)
    assert not torch.allclose(read, swapped, atol=1e-4)
    assert torch.allclose(swapped, start, atol=1e-6)


def test_every_solve_starts_without_a_previous_loop():
    decoder = _decoder()
    decoder.train()
    (layer, *_) = history_layers(decoder)
    seen = []
    original = type(layer).begin_solve

    def spy(self):
        seen.append(self._previous is not None)
        original(self)

    type(layer).begin_solve = spy
    try:
        _run(decoder, torch.randn(2, 5, 32))  # the first training forward probes
        _run(decoder, torch.randn(2, 5, 32))
    finally:
        type(layer).begin_solve = original
    # Forward 1: its own start, then the probe's two restarts. Forward 2: its start.
    assert len(seen) >= 4 and seen[0] is False and all(seen[1:])


def test_the_dashboard_finds_every_logged_reading():
    from praxis.metrics.descriptions import get_metric_descriptions
    from praxis.metrics.specialization import collect_activation_metrics

    decoder = _decoder()
    decoder.train()
    _run(decoder, torch.randn(2, 5, 32))
    logged = {
        k for k in collect_activation_metrics(decoder) if k.startswith("loop_history")
    }
    cards = get_metric_descriptions(decoder)
    assert logged == set(LoopHistoryActivation.metric_descriptions) <= set(cards)
    assert all(len(cards[k]["description"]) <= 180 for k in logged)


def test_combinations_that_cannot_keep_a_previous_loop_are_refused():
    with pytest.raises(ValueError, match="retrieval rank"):
        _decoder(expert="peer")
    with pytest.raises(ValueError, match="checkpoint-every"):
        _decoder(checkpoint_every=2)


def test_no_residual_runs_the_solved_loop():
    decoder = _decoder(residual_type="none", activation="serpent")
    decoder.train()
    x = torch.randn(2, 5, 32, requires_grad=True)
    out = _run(decoder, x)
    assert out.shape == x.shape and torch.isfinite(out).all()
    out.mean().backward()
    assert x.grad is not None
