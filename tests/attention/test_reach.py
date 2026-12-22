"""Tests for praxis/attention/reach.py: windowed attention whose longer reads are
parts of the same softmax, bought a rung at a time."""

import pytest
import torch

from praxis import PraxisConfig, registry
from praxis.attention.reach import STEPS, ReachAttention

SEGMENT, LENGTH = 4, 61


def _attention(key="infini_reach", **fields):
    torch.manual_seed(0)
    config = PraxisConfig(hidden_size=32, num_heads=4, num_queries=1, dropout=0.0)
    for name, value in {"encoding": "rope", "window_size": SEGMENT, **fields}.items():
        setattr(config, name, value)
    return registry.lookup("attention", key)(config).eval()


@pytest.fixture
def inputs():
    torch.manual_seed(1)
    docs = torch.ones(2, LENGTH, dtype=torch.long)
    docs[1, 25:] = 2
    return torch.randn(2, LENGTH, 32), docs


def _after(module, x, docs, rungs):
    module.open_sale()
    module.order(torch.as_tensor(rungs).expand(x.shape[:2]))
    out = module(x, block_ids=docs)[0]
    again = module(x, block_ids=docs)[0]
    module.close_sale()
    return out, again


@pytest.mark.parametrize("encoding", ["rope", "nope"])
def test_reading_everything_is_full_attention(inputs, encoding):
    x, docs = inputs
    reach = _attention(encoding=encoding)
    full = _attention("self_attention", encoding=encoding, window_size=None)
    full.load_state_dict(reach.state_dict(), strict=False)
    for ids in (None, docs):
        a, b = full(x, block_ids=ids)[0], reach(x, block_ids=ids)[0]
        assert torch.allclose(a, b, atol=1e-5)


def test_unbought_positions_see_their_window_and_nothing_else(inputs):
    x, _ = inputs
    reach = _attention()
    moved = x.clone()
    moved[:, : 8 * SEGMENT] += 3.0
    near, _ = _after(reach, x, None, 0)
    far, _ = _after(reach, moved, None, 0)
    assert torch.equal(near[:, 9 * SEGMENT :], far[:, 9 * SEGMENT :])
    for rungs in (1, 2):  # the memory alone, then a page of it
        near, _ = _after(reach, x, None, rungs)
        far, _ = _after(reach, moved, None, rungs)
        assert (near[:, 9 * SEGMENT :] - far[:, 9 * SEGMENT :]).abs().max() > 1e-3


def test_each_rung_comes_closer_to_full_attention(inputs):
    x, docs = inputs
    reach = _attention()
    full = reach(x, block_ids=docs)[0]
    gaps = [
        float((_after(reach, x, docs, r)[0] - full).norm())
        for r in range(reach.rungs + 1)
    ]
    assert all(a > b for a, b in zip(gaps, gaps[1:])) and gaps[-1] < 1e-4


def test_a_purchase_is_read_once_and_held(inputs):
    x, docs = inputs
    reach = _attention()
    reach.open_sale()
    reach.order(torch.full((2, LENGTH), reach.rungs))
    reach(x, block_ids=docs)
    first = reach.shelf
    reach(x + 1.0, block_ids=docs)
    assert reach.shelf is first and reach.pending is None
    # The next purchase replaces only the buyers' findings.
    buyers = torch.zeros(2, LENGTH, dtype=torch.long)
    buyers[:, 40:50] = 3
    reach.order(buyers)
    reach(x + 1.0, block_ids=docs)
    same = (reach.shelf.exact == first.exact).all(-1).all(1)
    assert same[buyers == 0].all() and not same[0, 40:50].any()


def test_only_the_latest_purchase_keeps_its_graph(inputs):
    x, docs = inputs
    reach = _attention()
    first, later = x.clone().requires_grad_(), x.clone().requires_grad_()
    reach.open_sale()
    reach.order(torch.full((2, LENGTH), reach.rungs))
    reach(first, block_ids=docs)
    buyers = torch.zeros(2, LENGTH, dtype=torch.long)
    buyers[:, 40:50] = 3
    reach.order(buyers)
    reach(later, block_ids=docs)
    total = sum(part.sum() for part in reach.shelf)
    reach.close_sale()
    old, new = torch.autograd.grad(total, (first, later), allow_unused=True)
    assert old is None and new is not None


def test_documents_and_the_future_stay_unread(inputs):
    x, docs = inputs
    reach = _attention()
    with torch.no_grad():
        reach.ask_again.normal_(0.0, 0.1)
    moved = x.clone()
    moved[1, :25] += 5.0  # the document before
    moved[0, 40:] += 5.0  # the future
    for rungs in range(reach.rungs + 1):
        a, b = (_after(reach, y, docs, rungs)[0] for y in (x, moved))
        assert torch.allclose(a[1, 25:], b[1, 25:], atol=1e-6)
        assert torch.allclose(a[0, :40], b[0, :40], atol=1e-6)


def test_the_bill_counts_what_is_there_to_read(inputs):
    x, docs = inputs
    reach = _attention()
    valid = torch.ones(2, LENGTH, dtype=torch.bool)
    valid[0, 50:] = False
    bill = reach.price_list(valid, docs)
    assert bill.shape == (2, LENGTH, 1 + len(STEPS))
    assert bill[0, : 2 * SEGMENT].sum() == 0 and bill[0, 50:].sum() == 0
    assert bill[1, 25:30].sum() == 0  # a new document has nothing behind its window
    assert (bill[0, 2 * SEGMENT] > 0).tolist() == [True, True, False, False, False]
    # The exact rungs are priced by the keys in them: 1, 2, 4 and the rest of 10.
    last = bill[0, 12 * SEGMENT + 1, 1:] - reach.num_heads * reach.head_dim**2
    assert (last / last[0]).tolist() == pytest.approx([1.0, 2.0, 4.0, 4.0])


def test_every_part_learns_and_gradients_are_finite(inputs):
    x, docs = inputs
    reach = _attention().train()
    x = x.requires_grad_()
    reach.open_sale()
    reach.order(torch.randint(0, reach.rungs + 1, (2, LENGTH)))
    reach(x, block_ids=docs)[0].square().sum().backward()
    assert x.grad.isfinite().all()
    for name in ("log_fuzzy", "ask_again"):
        grad = getattr(reach, name).grad
        assert grad.isfinite().all() and grad.abs().sum() > 0
    readings = reach.training_metrics()
    shares = [v for k, v in readings.items() if k.startswith("reach_share_")]
    assert len(shares) == 4 and sum(shares) == pytest.approx(1.0, abs=1e-4)


def test_every_reading_has_a_card():
    reach = _attention().train()
    reach(torch.randn(2, LENGTH, 32))
    own = {k for k in reach.training_metrics() if k.startswith("reach_")}
    assert own == set(ReachAttention.metric_descriptions) and len(own) == 6


def test_it_names_what_it_cannot_do():
    with pytest.raises(ValueError, match="encoding"):
        _attention(encoding="alibi")
    with pytest.raises(ValueError, match="query"):
        _attention(num_queries=2)
