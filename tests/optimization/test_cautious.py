"""Cautious rescaling counts only the rows a step touched."""

import torch
import torch.nn as nn
from pytorch_optimizer import Lion

from praxis.optimization import get_optimizer, get_optimizer_profile
from praxis.optimization.cautious import cautious_over_touched_rows, install


def _step(rows_read, install_fix):
    torch.manual_seed(0)
    bank = nn.Embedding(1024, 16)
    start = bank.weight.detach().clone()
    optimizer = Lion(bank.parameters(), lr=1e-3, cautious=True, weight_decay=0.0)
    if install_fix:
        install(optimizer)
    bank(torch.arange(rows_read)).sum().backward()
    optimizer.step()
    return (bank.weight.detach() - start).abs()[:rows_read].max().item()


def test_a_row_read_by_a_sparse_step_moves_by_the_learning_rate():
    assert _step(4, install_fix=True) <= 1e-3 * 1.01


def test_the_library_rescale_blows_up_a_sparse_step():
    assert _step(4, install_fix=False) > 1e-3 * 100


def test_a_dense_gradient_is_rescaled_as_the_library_does():
    torch.manual_seed(0)
    update, grad = torch.randn(8, 4), torch.randn(8, 4)
    ours, theirs = update.clone(), update.clone()
    cautious_over_touched_rows(ours, grad)
    Lion.apply_cautious(theirs, grad)
    assert torch.allclose(ours, theirs)


def test_every_built_optimizer_gets_the_row_aware_rescale():
    model = nn.Sequential(nn.Embedding(32, 8), nn.Linear(8, 8), nn.Linear(8, 32))
    profile, _ = get_optimizer_profile("Muon")
    optimizer = get_optimizer(model, **profile)
    seen = []

    def walk(o):
        if o is None:
            return
        if hasattr(o, "apply_cautious") and "apply_cautious" in vars(o):
            seen.append(o.apply_cautious)
        for attr in ("primary", "secondary", "optimizer", "base_optimizer"):
            child = getattr(o, attr, None)
            if child is not None and child is not o:
                walk(child)

    walk(optimizer)
    assert seen and all(f is cautious_over_touched_rows for f in seen)
