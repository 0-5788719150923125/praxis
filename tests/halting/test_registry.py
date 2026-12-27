"""Sweeps over every ``halting`` profile."""

import pytest
import torch

from praxis import registry

# Profiles that solve their loop to a fixed point instead of sampling a count.
SOLVING = {"equilibrium", "equilibrium_confirmed", "equilibrium_sloped"}
# Profiles that sample a training loop count.
SAMPLING = sorted(registry.namespace("halting").keys() - {"none"} - SOLVING)


@pytest.mark.parametrize("key", SAMPLING)
@pytest.mark.parametrize("depth", [6, 18])
def test_the_ramp_toward_multiple_steps_survives(pmf, key, depth):
    """The property that keeps the model from exiting at one loop constantly:
    halting at 1 is LESS likely than halting at 2. True of the paper's curve and
    it has to stay true of any replacement, or the prior stops teaching depth."""
    p = pmf(key, depth)
    assert p[0] < p[1]


def test_other_profiles_leave_the_loop_untouched(halting):
    """The three loop hooks are identities everywhere but the re-reading loops."""
    x = torch.randn(2, 5, 16)
    for key in registry.namespace("halting").keys() - {"kl_log_reinject"} - SOLVING:
        h = halting(key, 6)
        assert h.initial_state(x) is x
        assert h.inject(x, 0) is x
        assert h.settle(x) is x
