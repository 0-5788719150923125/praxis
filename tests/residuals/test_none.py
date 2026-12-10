"""Tests for praxis/residuals/none.py: no skip path."""

import torch

from praxis import registry


def test_the_branch_output_replaces_the_state():
    module = registry.lookup("residuals", "none")(16, num_depths=4)
    x, branch = torch.randn(2, 5, 16), torch.randn(2, 5, 16)
    residual, beta = module.connect_width(x)
    merged = module.connect_depth(residual, branch, beta, current_depth=2)
    assert torch.equal(module.format_state(merged), branch)
    assert list(module.parameters()) == []
