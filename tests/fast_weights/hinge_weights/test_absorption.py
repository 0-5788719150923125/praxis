"""Tests for praxis/fast_weights/hinge_weights/absorption.py: members the model no
longer misses leave the cache."""

import pytest
import torch

from praxis import PraxisConfig, PraxisForCausalLM
from praxis.fast_weights.hinge_weights.absorption import _tail_bits, absorb
from praxis.fast_weights.hinge_weights.cache import FEWEST, SPAN, SupportCache

DIM = 32


def _absorbing(sets=4):
    torch.manual_seed(0)
    return SupportCache(DIM, vocab=64, sets=sets, novelty=True, absorb=True).train()


def _admit(cache, corrections, stride=1, start=20):
    """One trained forward whose positions ``start``.. all surprised the enclave,
    each with its correction ``[N, DIM]``; position p has read ``stride * p``
    tokens, so each one missed ``stride``."""
    count = len(corrections)
    length = start + count + 1
    surprise = torch.zeros(1, length - 1)
    surprise[0, start : start + count] = 2.0
    padded = torch.randn(1, length - 1, DIM)
    padded[0, start : start + count] = corrections
    states = torch.randn(1, length, DIM)
    ids = torch.randint(0, 64, (1, stride * length + 1))
    cache.hold_text(ids, (stride * torch.arange(length)).expand(1, -1), None)
    cache.begin()
    cache(states, record=True)
    cache.loss()
    cache.observe(
        states[:, :-1],
        padded,
        torch.rand(1, length - 1),
        surprise,
        torch.ones(1, length - 1, dtype=torch.bool),
        None,
    )
    cache.release()


def test_absorb_needs_novelty():
    with pytest.raises(ValueError, match="novelty"):
        SupportCache(DIM, vocab=64, sets=4, absorb=True)


def test_a_member_keeps_how_many_tokens_it_missed_and_its_whole_text():
    cache = _absorbing()
    _admit(cache, torch.eye(DIM)[:3], stride=3)
    tokens, missed, slot, member = cache.windows()
    assert tokens.shape == (3, SPAN) and (tokens >= 0).all()
    assert missed.tolist() == [3, 3, 3]
    assert member.tolist() == [0, 1, 2]


def test_a_member_read_as_well_as_ordinary_text_leaves_and_counts_as_promoted():
    cache = _absorbing()
    basis = torch.eye(DIM)
    _admit(cache, basis[:3])
    _admit(cache, basis[3:6])
    _, _, slot, member = cache.windows()
    assert len(slot) == 6
    usual = torch.full((6,), 2.0)
    # First set: one absorbed, two still hard. Second: two absorbed, one left.
    held = torch.tensor([1.0, 4.0, 4.0, 1.5, 2.0, 4.0])
    cache.let_absorbed_go(slot, member, held, usual)
    assert int(cache.promoted) == 3
    sizes = sorted(cache.members().sum(-1).tolist(), reverse=True)
    assert sizes[:2] == [2, 0]  # the second set fell under FEWEST and went
    assert FEWEST == 2
    checked, absorbed, gap = cache._absorbed
    assert checked == 1.0 and absorbed == pytest.approx(0.5)
    assert gap == pytest.approx(float(held.median()) - 2.0)


def test_the_tail_is_scored_and_nothing_before_it():
    class Fixed(torch.nn.Module):
        def forward(self, input_ids, labels):
            logits = torch.zeros(*input_ids.shape, 4)
            # Certain of every next token after position 10, uniform before.
            logits[:, 10:, :] = -50.0
            logits[:, 10:-1].scatter_(-1, input_ids[:, 11:, None], 50.0)
            return type("Out", (), {"logits": logits})()

    tokens = torch.randint(0, 4, (2, SPAN))
    bits = _tail_bits(Fixed(), tokens, torch.tensor([3, 10]), aligned=False)
    assert bits[0] == pytest.approx(0.0, abs=1e-4)  # the last 3 were certain
    assert 0.5 < float(bits[1]) < 2.0  # the last 10 reach back into uniform ones


def _model(**overrides):
    torch.manual_seed(0)
    fields = dict(
        vocab_size=64,
        hidden_size=DIM,
        embed_size=DIM,
        num_heads=4,
        depth=8,
        num_layers=1,
        decoder_type="sequential",
        block_type="transformer",
        attention_type="self_attention",
        halting_type="equilibrium",
        fast_weights="hinge_absorbed",
    )
    fields.update(overrides)
    return PraxisForCausalLM(PraxisConfig(**fields))


def test_an_absorbing_model_trains_checks_its_members_and_reports():
    model = _model().train()
    hinge = model.decoder.fast_weights
    assert hinge.even_writes and hinge.cache.absorb
    assert "ungraded" not in [name for name, _, _ in hinge.probes()]
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(12):
        ids = torch.randint(0, 64, (2, 48))
        model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    cache = hinge.cache
    assert int(cache.admitted) > 0 and cache.windows() is not None
    before = int(cache.members().sum())
    absorb(model, ids, aligned=False, step=0)
    assert model.training  # handed back as it came
    assert cache._absorbed is not None
    assert int(cache.members().sum()) <= before - int(cache.promoted)
    model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
    metrics = model.decoder.get_metrics()
    for name in ("cache_promoted", "cache_absorbed", "cache_absorb_gap"):
        assert f"fast_weights/{name}" in metrics
