"""Tests for praxis/halting/equilibrium.py: the re-reading loop solved to its
fixed point, with the gradient through the last loop only."""

import re
from types import SimpleNamespace

import pytest
import torch

from praxis import PraxisConfig, registry
from praxis.containers import LossContainer
from praxis.halting.equilibrium import POSITION_BUCKETS, TOLERANCE


def _equilibrium(depth=8, num_layers=1, hidden=16):
    return registry.lookup("halting", "equilibrium")(
        SimpleNamespace(depth=depth, num_layers=num_layers, hidden_size=hidden)
    )


def _drive(h, states):
    """Feed scripted loop-boundary states to ``check``; return the loop it stopped at."""
    h.get_depth()
    h.seed(states[0])
    for depth, state in enumerate(states):
        if h.check(state, depth):
            return depth + 1
    return None


def test_the_solve_stops_once_the_residual_is_under_tolerance():
    h = _equilibrium(depth=12)
    fixed, d = torch.randn(2, 5, 16), torch.randn(2, 5, 16)
    states = [fixed + 0.5**k * d for k in range(12)]
    stopped = _drive(h, states)
    # The relative residual halves each loop; it must stop at the first loop
    # where it is under tolerance, not run the budget.
    residuals = [
        float((states[k] - states[k - 1]).norm() / states[k].norm()) for k in range(1, 12)
    ]
    expected = 1 + next(k for k, r in enumerate(residuals, start=1) if r < TOLERANCE)
    assert stopped == expected < 12
    readings = h._readings["train"]
    assert readings["converged"] == 1.0 and readings["residual"] < TOLERANCE
    assert readings["first_residual"] > readings["residual"]
    assert readings["contraction"] == pytest.approx(0.5, rel=0.05)
    assert readings["settled_e1"] == 1.0


def test_a_state_that_never_settles_runs_the_budget():
    h = _equilibrium(depth=6)
    states = [torch.randn(2, 5, 16) for _ in range(6)]
    assert _drive(h, states) == 6
    readings = h._readings["train"]
    assert readings["converged"] == 0.0 and readings["loops"] == 6.0
    assert h._train_hist[6] == 1


def test_the_state_is_cut_at_every_loop_but_the_input_keeps_its_graph():
    h = _equilibrium(depth=8, num_layers=2)
    x = torch.randn(2, 5, 16, requires_grad=True)
    z = torch.randn(2, 5, 16, requires_grad=True)
    h.seed(x)
    h.inject(z, 0).sum().backward()  # loop start: the state is detached
    assert z.grad is None and x.grad is not None
    h.inject(z, 1).sum().backward()  # inside a loop: the state keeps its graph
    assert z.grad is not None


def test_depth_must_hold_two_loops():
    with pytest.raises(ValueError, match="at least twice"):
        _equilibrium(depth=4, num_layers=4)


def test_equilibrium_runs_through_the_decoder():
    """Training and inference both solve; the gradient reaches the input and the
    adapter through the last loop; every reading matches a card."""
    from praxis.metrics.training_metrics import COMPOSITE_METRIC_REGISTRY

    torch.manual_seed(0)
    config = PraxisConfig(
        hidden_size=64,
        embed_size=64,
        num_heads=4,
        depth=6,
        num_layers=1,
        num_experts=3,
        decoder_type="sequential",
        block_type="recurrent",
        halting_type="equilibrium",
    )
    decoder = registry.lookup("decoders", "sequential")(config)
    x = torch.randn(2, 7, config.hidden_size, requires_grad=True)

    decoder.train()
    out, _, _, _ = decoder(x, losses=LossContainer())
    out.mean().backward()
    assert decoder.halting.adapter.weight.grad is not None
    assert x.grad is not None and x.grad.abs().sum() > 0

    decoder.eval()
    with torch.no_grad():
        out, _, _, _ = decoder(x.detach(), losses=LossContainer())
    assert out.shape == x.shape

    metrics = decoder.halting.get_metrics()
    assert sum(decoder.halting._train_hist.values()) == 1
    assert sum(decoder.halting._eval_hist.values()) == 1
    patterns = [
        re.compile(c["key_pattern"]) if "key_pattern" in c else re.compile(re.escape(c["key"]) + "$")
        for c in COMPOSITE_METRIC_REGISTRY
        if c["key"].startswith("equilibrium")
    ]
    readings = [k for k in metrics if re.match(r"^halting/(train|eval)_(?!r_)", k)]
    assert readings
    # The first training forward is a warm-start probe forward.
    for key in (
        "warm_loops",
        "random_loops",
        "warm_position_loops",
        "random_position_loops",
        "cold_position_loops",
        "start_gap",
    ):
        assert f"halting/train_{key}" in metrics, key
    for key in (
        "time_residual",
        "input_time_residual",
        "pair_residual",
        "residual_head",
        "residual_tip",
    ):
        assert f"halting/eval_{key}" in metrics, key
    for key in readings:
        assert any(p.match(key) for p in patterns), key


def test_every_loop_is_one_function():
    """Blocks see the first loop's depth indices on every loop, and the per-depth
    activation bank holds one shape per block rather than one per step."""
    from praxis.activations.depth import DepthActivation, build_depth_activation

    h = _equilibrium(depth=12, num_layers=3)
    assert [h.block_depth(d) for d in range(12)] == [0, 1, 2] * 4
    assert registry.lookup("halting", "kl_log")(
        SimpleNamespace(depth=12, num_layers=3, hidden_size=16)
    ).block_depth(7) == 7

    folded = SimpleNamespace(depth=32, num_layers=1, halting_type="equilibrium")
    unfolded = SimpleNamespace(depth=32, num_layers=1, halting_type="kl_log")
    assert not isinstance(build_depth_activation("serpent", folded), DepthActivation)
    assert isinstance(build_depth_activation("serpent", unfolded), DepthActivation)


def test_tokens_that_share_a_fixed_point_settle_at_once_from_a_warm_start():
    """A contraction whose fixed point is the same at every position: from the
    previous token's answer a token is already there, from noise it is not."""
    h = _equilibrium(depth=40)
    target = torch.randn(1, 1, 16).expand(2, 6, 16).contiguous()

    def step(state):
        return target + 0.5 * (state - target)

    # Cold solve, scripted through ``check`` from a noise start.
    states, state = [], torch.randn(2, 6, 16)
    for _ in range(40):
        state = step(state)
        states.append(state)
    stopped = _drive(h, states)
    assert stopped is not None and stopped < 40
    readings = h._readings["train"]
    assert readings["time_residual"] < TOLERANCE  # neighbors coincide
    assert set(POSITION_BUCKETS) <= {
        k.removeprefix("residual_") for k in readings if k.startswith("residual_")
    }

    assert h.wants_probe()
    h.probe(states[stopped - 1], step)
    readings = h._readings["train"]
    assert readings["warm_position_loops"] == 1.0
    assert readings["cold_position_loops"] > 3.0
    assert readings["start_gap"] < TOLERANCE


def test_no_probe_in_inference():
    h = _equilibrium(depth=8)
    h.eval()
    states = [torch.randn(2, 5, 16) for _ in range(8)]
    _drive(h, states)
    assert not h.wants_probe()


def test_padding_does_not_decide_when_the_solve_stops():
    """Real positions settle; a padded tail that never does must not hold the
    solve open, nor show up in the readings."""
    h = _equilibrium(depth=20)
    fixed, d = torch.randn(2, 6, 16), torch.randn(2, 6, 16)
    valid = torch.ones(2, 6, dtype=torch.bool)
    valid[:, 4:] = False
    states = []
    for k in range(20):
        state = fixed + 0.5**k * d
        state[:, 4:] = torch.randn(2, 2, 16)  # padding churns forever
        states.append(state)
    h.get_depth()
    h.seed(states[0])
    h.mask(valid)
    stopped = next(k + 1 for k, s in enumerate(states) if h.check(s, k))
    assert stopped < 20
    readings = h._readings["train"]
    assert readings["converged"] == 1.0 and readings["settled_e1"] == 1.0
    assert readings["residual_tip"] < TOLERANCE


def test_the_random_partner_is_another_real_position_of_the_same_sequence():
    from praxis.halting.equilibrium import _random_partner

    weight = torch.ones(3, 9)
    weight[1, 5:] = 0.0
    for _ in range(20):
        partner = _random_partner(weight)
        positions = torch.arange(9).expand(3, 9)
        assert bool((partner != positions)[weight > 0].all())
        assert bool((partner[1] < 5).all())


def test_a_live_tip_steepens_the_tilt():
    """Head positions contract fast and the tip slowly: the tip-over-head tilt
    must rise from the first refinement to exit."""
    h = _equilibrium(depth=30)
    fixed, d = torch.randn(1, 8, 16), torch.randn(1, 8, 16)
    rate = torch.linspace(0.3, 0.8, 8).view(1, 8, 1)  # head fast, tip slow
    states = [fixed + rate**k * d for k in range(30)]
    _drive(h, states)
    r = h._readings["train"]
    # The fast head takes the larger first step, then settles; the tip ends live.
    assert r["tilt_exit"] > 0 > r["tilt_first"]
    assert r["abs_tilt_exit"] > r["abs_tilt_first"]
