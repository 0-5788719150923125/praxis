"""Tests for praxis/winding: a route around two loops, read coarse to fine."""

import re
from itertools import product
from types import SimpleNamespace

import pytest
import torch

from praxis import PraxisConfig, PraxisForCausalLM
from praxis.metrics.effort_probe import effort_costs
from praxis.metrics.training_metrics import (
    COMPOSITE_METRIC_REGISTRY,
    TRAINING_METRIC_REGISTRY,
)
from praxis.metrics.winding_probe import winding_costs
from praxis.winding.figure_eight import (
    POINTS,
    SPACING,
    FigureEight,
    hinge_share,
    running_product,
    turn_after,
)

DIM = 32


def _module(**kwargs):
    torch.manual_seed(0)
    return FigureEight(SimpleNamespace(hidden_size=DIM), groups=4, **kwargs)


def _loud(module):
    """The same module after its maps have left zero."""
    torch.manual_seed(1)
    with torch.no_grad():
        for line in (*module.tell, module.refine):
            line.weight.normal_(std=0.1)
    return module


def _walk(module, dials):
    return running_product(module._turns(dials))


def _model(**overrides):
    torch.manual_seed(0)
    fields = dict(
        vocab_size=64,
        hidden_size=DIM,
        embed_size=DIM,
        num_heads=4,
        depth=16,
        num_layers=1,
        decoder_type="sequential",
        block_type="transformer",
        attention_type="infini_reach",
        window_size=4,
        num_queries=1,
        halting_type="equilibrium",
        fast_weights="hinge_effort",
        winding="figure_eight",
    )
    fields.update(overrides)
    return PraxisForCausalLM(PraxisConfig(**fields))


def _labels(ids):
    return ids[:, 1:].contiguous()


@pytest.fixture(scope="module")
def trained():
    model = _model().train()
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(18):
        ids = torch.randint(1, 64, (2, 32))
        model(input_ids=ids, labels=_labels(ids)).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    return model


def test_the_running_product_is_the_trips_taken_one_by_one():
    module, dials = _module(), torch.randn(2, 13, 4)
    turns, here = module._turns(dials), torch.zeros(2, 4, 4)
    here[..., 0] = 1.0
    route = _walk(module, dials)
    assert torch.equal(route[:, 0], here)
    for t in range(13):
        here = turn_after(here, turns[:, t])
        assert torch.allclose(route[:, t + 1], here, atol=1e-5)


def test_the_fold_keeps_every_list_of_trips_apart_and_flat_only_counts_them():
    module = _module()
    ways = torch.tensor(list(product((1.0, -1.0), repeat=8)))
    dials = 1.2309594 * ways.unsqueeze(-1).expand(-1, -1, 4)  # arccos(1/3)
    for flat, places in ((False, 2**8), (True, 8 + 1)):
        module.flat = flat
        ends = _walk(module, dials)[:, -1, 0]
        assert len(ends.mul(1e4).round().unique(dim=0)) == places


def test_at_the_first_step_it_changes_nothing():
    module, x = _module(), torch.randn(2, 20, DIM)
    module.begin(x)
    assert torch.equal(module(x), x)


def test_the_hinge_drops_what_trails_by_more_than_the_margin():
    said = hinge_share(torch.tensor([2.0, 1.75, 1.0, -3.0]))
    assert said.tolist() == [1.0, 0.75, 0.0, 0.0]


def test_a_position_sees_only_its_past_and_its_own_document():
    module, x = _loud(_module()), torch.randn(1, 40, DIM)
    docs = (torch.arange(40) >= 17).long().unsqueeze(0)

    def read(inputs, docs=docs):
        module.begin(inputs, docs=docs)
        return module(x) - x

    base = read(x)
    later, earlier = x.clone(), x.clone()
    later[:, 30:] = torch.randn(1, 10, DIM)
    earlier[:, :17] = torch.randn(1, 17, DIM)
    assert torch.allclose(read(later)[:, :30], base[:, :30], atol=1e-5)
    assert torch.allclose(read(earlier)[:, 17:], base[:, 17:], atol=1e-4)
    alone = _loud(_module())
    alone.begin(x[:, 17:])
    assert torch.allclose(alone(x[:, 17:]) - x[:, 17:], base[:, 17:], atol=1e-4)


def test_the_same_trips_in_another_order_read_differently_only_when_folded():
    module, x = _loud(_module()), torch.randn(1, 12, DIM)
    swapped = x.clone()
    swapped[:, 3], swapped[:, 7] = x[:, 7], x[:, 3]
    for flat in (False, True):
        module.flat = flat
        ends = []
        for inputs in (x, swapped):
            module.begin(inputs)
            ends.append(module._route[0][:, -1])
        assert torch.allclose(*ends, atol=1e-5) == flat


def test_a_purchase_is_read_once_and_held():
    module, x = _loud(_module()), torch.randn(1, 40, DIM)
    module.begin(x)
    module.open_sale()
    assert torch.equal(module(x), x)  # nothing bought yet
    bought = (torch.arange(40) % (module.rungs + 1)).unsqueeze(0)
    module.order(bought)
    told = module(x) - x
    assert bool((told[bought == 0] == 0).all()) and bool((told[bought > 0] != 0).any())
    other = torch.randn_like(x)
    assert torch.allclose(module(other) - other, told, atol=1e-5)
    # A later purchase replaces what its buyers hold and nobody else's.
    module.order((bought == 1).long() * module.rungs)
    again = module(other) - other
    kept = bought != 1
    assert torch.allclose(again[kept], told[kept], atol=1e-5)
    assert not torch.allclose(again[~kept], told[~kept], atol=1e-3)
    module.close_sale()


def test_only_the_latest_purchase_keeps_its_graph():
    module, x = _loud(_module()), torch.randn(1, 40, DIM)
    first, later = x.clone().requires_grad_(), x.clone().requires_grad_()
    module.begin(x)
    module.open_sale()
    module.order(torch.full((1, 40), module.rungs))
    module(first)
    module.order((torch.arange(40) % 2).unsqueeze(0) * module.rungs)
    module(later)
    total = module.shelf.sum()
    module.close_sale()
    old, new = torch.autograd.grad(total, (first, later), allow_unused=True)
    assert old is None and new is not None


def test_each_rung_adds_a_finer_look():
    module, x = _loud(_module()), torch.randn(1, 200, DIM)
    changed = x.clone()
    # A finer look reaches POINTS * spacing patches back, so a change in one patch can
    # only show where the look still covers it, beside the whole route.
    with torch.no_grad():
        module.tell[0].weight.zero_()
        module.refine.weight.zero_()
    at = 20
    changed[:, at] = torch.randn(DIM)
    for rung, apart in enumerate(SPACING, start=2):
        with torch.no_grad():
            for i, line in enumerate(module.tell):
                line.weight.normal_() if i == rung - 1 else line.weight.zero_()
        reads = []
        for inputs in (x, changed):
            module.begin(inputs)
            reads.append(module(x) - x)
        moved = (reads[0] - reads[1]).abs().amax(-1)[0] > 1e-3
        assert moved.nonzero().min() >= at
        assert moved.nonzero().max() == at + POINTS * apart - 1


def test_the_stored_vectors_and_the_coarser_look_steer_the_pattern():
    x = torch.randn(1, 40, DIM)

    def read(advice=None, unadvised=False, refine=True):
        module = _loud(_module())
        if not refine:
            with torch.no_grad():
                module.refine.weight.zero_()
        module.begin(x)
        module.advice, module.unadvised = advice, unadvised
        return module(x)

    advice = torch.randn(1, 40, DIM)
    assert not torch.allclose(read(advice), read())
    assert torch.equal(read(advice, unadvised=True), read())
    assert not torch.allclose(read(), read(refine=False))


def test_the_loss_reaches_every_part():
    model = _model().train()
    _loud(model.decoder.winding)
    ids = torch.randint(1, 64, (2, 32))
    # Only a later forward has stored vectors to hear.
    for _ in range(3):
        model.zero_grad()
        model(input_ids=ids, labels=_labels(ids)).loss.backward()
        ids = torch.randint(1, 64, (2, 32))
    for name, parameter in model.decoder.winding.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name


def test_the_market_sells_the_route_beside_the_reads(trained):
    effort = trained.decoder.fast_weights.effort
    assert [name for name, _ in effort._ladders] == ["reach", "winding"]
    assert set(effort.books) == {"reach", "winding"}
    bare = _model(winding="none").decoder.fast_weights.effort
    assert bare.loop_work == effort.loop_work  # its work is in its price
    costs = trained.decoder.winding.price_list(torch.tensor([[True, False]]), None)
    assert bool((costs[0, 0] > 0).all()) and bool((costs[0, 1] == 0).all())


def test_the_ladders_take_turns_being_tried(trained):
    effort = trained.train().decoder.fast_weights.effort
    effort._turn, tried = 0, []
    ids = torch.randint(1, 64, (2, 32))
    for _ in range(4):
        effort._forwards = 0
        trained(input_ids=ids, labels=_labels(ids))
        tried.append([name for name, _ in effort._ladders][effort._on_trial])
    assert tried == ["reach", "winding"] * 2


@pytest.mark.parametrize("turn", [0, 1])
def test_a_trial_leaves_no_trace(trained, turn):
    ids = torch.randint(1, 64, (2, 32))
    effort = trained.train().decoder.fast_weights.effort
    state = {k: v.clone() for k, v in trained.state_dict().items()}
    trials, out = effort._try_rungs, {}
    for tried in (True, False):
        trained.load_state_dict(state)
        effort._forwards, effort._turn = 0, turn
        effort._try_rungs = trials if tried else (lambda *args: None)
        torch.manual_seed(5)
        out[tried] = trained(input_ids=ids, labels=_labels(ids)).logits.detach()
    del effort._try_rungs
    trained.load_state_dict(state)
    assert torch.equal(out[True], out[False])


def test_the_model_stays_causal(trained):
    trained.eval()
    ids = torch.randint(1, 64, (2, 32))
    other = ids.clone()
    other[:, 24:] = torch.randint(1, 64, (2, 8))
    effort = trained.decoder.fast_weights.effort
    sell = effort.sell
    effort.sell = lambda state, loop, stop, ahead=None: sell(state, loop, False, ahead)
    try:
        with torch.no_grad():
            outs = []
            for tokens in (ids, other):
                torch.manual_seed(3)
                outs.append(trained(input_ids=tokens).logits[:, :24])
    finally:
        del effort.sell
        trained.train()
    assert torch.allclose(*outs, atol=1e-4)


def test_the_probes_and_the_cards_cover_it(trained):
    ids = torch.randint(1, 64, (2, 32))
    trained.eval()
    route = trained.decoder.winding
    costs = {**winding_costs(trained, ids), **effort_costs(trained, ids)}
    trained.train()
    for key in (
        "val_winding_off",
        "val_winding_flat",
        "val_winding_unadvised",
        "val_effort_winding_first",
    ):
        assert torch.isfinite(costs[key]) and key in TRAINING_METRIC_REGISTRY
    assert (route.limit, route.flat, route.unadvised) == (None, False, False)
    patterns = [
        c.get("key_pattern") for c in COMPOSITE_METRIC_REGISTRY if c.get("key_pattern")
    ]
    keys = [k for k in trained.get_metrics() if "winding" in k]
    uncarded = ("error", "paid")
    for key in keys:
        if not any(word in key for word in uncarded):
            assert any(re.search(p, key) for p in patterns), key
    assert {"winding/bend_mean", "winding/pattern_moved"} <= set(keys)
    assert winding_costs(_model(winding="none"), ids) == {}


def test_it_runs_without_a_market():
    model = _model(fast_weights="none", halting_type="none", depth=2).train()
    _loud(model.decoder.winding)
    ids = torch.randint(1, 64, (2, 32))
    model(input_ids=ids, labels=_labels(ids)).loss.backward()
    assert model.decoder.winding.dial.weight.grad.abs().sum() > 0


def test_it_refuses_a_decoder_that_does_not_run_it():
    with pytest.raises(ValueError, match="sequential"):
        _model(decoder_type="parallel_mean", fast_weights="none", halting_type="none")
