"""The code-shape probe: where a code lands between local and distributed.

The reads must separate a one-hot code from a dense one at the reference values
the docstring states, ignore what every input shares, and be taken from a real
model's feedforward and classifier at the state its loop ended on.
"""

import pytest
import torch
import torch.nn as nn

from praxis.metrics.code_probe import code_probe, code_shape, effective_rank

WIDTH = 64


def _local(n=4096, width=WIDTH):
    """One unit per pattern: a grandmother-cell code."""
    generator = torch.Generator().manual_seed(0)
    return nn.functional.one_hot(
        torch.randint(0, width, (n,), generator=generator), width
    ).float()


def _dense(n=4096, width=WIDTH):
    return torch.randn(n, width, generator=torch.Generator().manual_seed(0))


def test_a_local_code_occupies_one_unit_and_a_dense_one_a_third():
    local, dense = code_shape(_local()), code_shape(_dense())
    assert local["population"] == pytest.approx(1 / WIDTH, rel=0.1)
    assert local["lifetime"] == pytest.approx(1 / WIDTH, rel=0.1)
    assert dense["population"] == pytest.approx(1 / 3, abs=0.03)
    assert dense["lifetime"] == pytest.approx(1 / 3, abs=0.03)


def test_rank_reads_directions_not_locality():
    """A one-hot code spreads over every direction, as a dense one does; rank
    alone cannot tell them apart, which is why population is read beside it."""
    assert code_shape(_local())["rank"] > 0.9
    assert code_shape(_dense())["rank"] > 0.9
    low = _dense(width=4) @ torch.randn(4, WIDTH)
    assert code_shape(low)["rank"] < 4 / WIDTH + 0.02


def test_rank_is_corrected_for_a_short_sample():
    """An isotropic code read on barely more rows than it is wide still reads
    near full rank, instead of the raw estimate's much lower value."""
    assert effective_rank(_dense(n=2 * WIDTH) - _dense(n=2 * WIDTH).mean(0)) > 0.85


def test_what_every_input_shares_is_not_counted():
    offset = 5.0 * torch.randn(WIDTH)
    plain, shifted = code_shape(_local()), code_shape(_local() + offset)
    for read in ("population", "lifetime", "rank"):
        assert shifted[read] == pytest.approx(plain[read], rel=1e-4)


class _Looped(nn.Module):
    """A decoder that calls one feedforward twice, as a recurrent loop does:
    first on a dense state, last on a one-hot one."""

    def __init__(self):
        super().__init__()
        self.ffn = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, WIDTH))

    def forward(self, x):
        last = self.ffn[-1]
        last(_dense(n=x.size(0) * x.size(1)).view(*x.shape[:2], WIDTH))
        return last(_local(n=x.size(0) * x.size(1)).view(*x.shape[:2], WIDTH))


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = _Looped()
        self.classifier = nn.Linear(WIDTH, 8)

    def forward(self, input_ids, labels=None):
        b, t = input_ids.shape
        return self.classifier(self.decoder(torch.zeros(b, t, WIDTH)))


def test_the_loop_is_read_at_the_state_it_ended_on():
    stats = code_probe(_Model(), torch.zeros(8, 256, dtype=torch.long))
    assert stats["val_code_population"] == pytest.approx(1 / WIDTH, rel=0.1)
    assert set(stats) == {
        "val_code_population",
        "val_code_lifetime",
        "val_code_rank",
        "val_code_readout_rank",
    }


def test_a_model_with_neither_read_reports_nothing():
    class Bare(nn.Module):
        def forward(self, input_ids, labels=None):
            return None

    assert code_probe(Bare(), torch.zeros(2, 8, dtype=torch.long)) == {}


def test_a_praxis_model_reports_every_read_in_range():
    from praxis import PraxisConfig, PraxisForCausalLM

    model = PraxisForCausalLM(
        PraxisConfig(vocab_size=64, hidden_size=32, embed_size=32, depth=2)
    ).eval()
    stats = code_probe(model, torch.randint(0, 64, (2, 32)))
    assert len(stats) == 4
    assert all(0.0 < value <= 1.0 for value in stats.values()), stats
