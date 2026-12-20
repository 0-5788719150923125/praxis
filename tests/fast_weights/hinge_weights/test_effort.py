"""Tests for praxis/fast_weights/hinge_weights/effort.py: positions buy the loops of the solve at a
price, on the forecasts of support vectors that kept what more loops once bought."""

import pytest
import torch

from praxis import PraxisConfig, PraxisForCausalLM
from praxis.fast_weights.hinge_weights.cache import LENGTH, SupportCache
from praxis.fast_weights.hinge_weights.effort import (
    CYCLE,
    EFFORT,
    PRICED,
    Effort,
    best_rate,
    clearing_price,
    rung_bids,
    sale_points,
)
from praxis.ladders import Ladder
from praxis.metrics.effort_probe import effort_costs

DIM = 32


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
        attention_type="self_attention",
        halting_type="equilibrium",
        fast_weights="hinge_effort",
    )
    fields.update(overrides)
    return PraxisForCausalLM(PraxisConfig(**fields))


def _labels(ids):
    return ids[:, 1:].contiguous()


@pytest.fixture(scope="module")
def trained():
    """A model that has been through enough forwards to have prices."""
    model = _model().train()
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(3 * len(CYCLE)):
        ids = torch.randint(1, 64, (2, 32))
        model(input_ids=ids, labels=_labels(ids)).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    return model


def _effort(model):
    return model.decoder.fast_weights.effort


def _loops(model, effort, ids, **kwargs):
    """Loops one eval forward runs, and how many each position stopped after."""
    seen = {"loops": 0}
    sell, release = effort.sell, effort.release

    def spy(hidden_states, loop, stop, ahead=None):
        seen["loops"] = loop
        return sell(hidden_states, loop, False, ahead)

    def read(hidden_states):
        seen["stopped"] = effort._stopped_at.clone()
        release(hidden_states)

    effort.sell, effort.release = spy, read
    try:
        with torch.no_grad():
            out = model.eval()(input_ids=ids, **kwargs)
    finally:
        del effort.sell, effort.release
    return seen, out


def test_blocks_double_and_tile_the_solve():
    assert sale_points(32) == [2, 4, 8, 16]
    assert sale_points(4) == [2]
    effort = Effort(SupportCache(DIM, vocab=64, sets=4), 32)
    assert effort.points[0] + effort.cost.sum() == 32
    with pytest.raises(ValueError, match="effort"):
        Effort(SupportCache(DIM, vocab=64, sets=4), 2)


def test_a_bid_looks_past_a_useless_block_to_a_useful_one():
    cost = torch.tensor([2.0, 4.0, 8.0])
    assert best_rate(torch.tensor([0.0, 6.0, 0.0]), cost, 0) == pytest.approx(1.0)
    assert best_rate(torch.tensor([4.0, 0.0, 0.0]), cost, 0) == pytest.approx(2.0)
    assert best_rate(torch.tensor([4.0, -1.0, -1.0]), cost, 1) < 0


def test_the_price_spends_the_budget_and_no_more():
    torch.manual_seed(0)
    cost = torch.tensor([2.0, 4.0, 8.0, 16.0])
    bids = torch.rand(4000, 4).cummin(-1).values
    for loops in (1.0, 3.0, 9.0):
        price = clearing_price(bids, cost, loops)
        bought = bids > price
        assert float((bought * cost).sum(-1).mean()) == pytest.approx(loops, abs=0.02)
    # Nothing left to want: the price is 0 and the rest of the budget is unspent.
    assert clearing_price(bids, cost, 30.0) == 0
    assert clearing_price(bids - 2, cost, 1.0) == 0


def test_prices_fall_as_the_budget_grows(trained):
    low, medium, high = _effort(trained).price.tolist()
    assert low >= medium >= high >= 0


def test_receipts_are_the_bits_each_block_bought():
    model = _model().train()
    effort = _effort(model)
    ids = torch.randint(1, 64, (2, 24))
    model(input_ids=ids, labels=_labels(ids))  # the enclave's first grades
    paid = {}
    settle = effort.settle

    def spy(grade):
        due = effort._due
        paid["newcomer"], paid["states"] = due["newcomer"], due["states"]

        def keep(states, row):
            paid["bits"], paid["paid"] = grade(states, row)
            return paid["bits"], paid["paid"]

        return settle(keep)

    effort.settle = spy
    out = model(input_ids=ids, labels=_labels(ids))
    slot, row, places = paid["newcomer"]
    # The last state graded is the one the model answered from.
    real = torch.nn.functional.cross_entropy(
        out.logits[row, :23].float(), ids[row, 1:], reduction="none"
    ) / torch.log(torch.tensor(2.0))
    assert torch.allclose(paid["bits"][-1][:-1], real.detach(), atol=1e-4)
    assert paid["paid"].tolist() == [True] * 23 + [False]
    gains = (paid["bits"][:-1] - paid["bits"][1:]).t()
    stored = effort.depth.receipts[slot, : len(places), : gains.shape[1]]
    kept = paid["paid"][places]
    assert torch.allclose(stored[kept], gains[places][kept], atol=1e-5)
    assert bool(effort.depth.known[slot].any())
    assert int(effort.cache.length[slot]) == len(places)


def test_only_full_solves_admit_sets_so_every_set_has_receipts(trained):
    effort = _effort(trained)
    live = effort.cache.length > 0
    assert torch.equal(live, effort.depth.known[:, 0])


def test_positions_that_stop_hold_their_state_and_all_run_the_closing_loop(trained):
    effort = _effort(trained)
    effort.train()
    ids = torch.randint(1, 64, (2, 24))
    effort.level = "medium"
    before = effort.price.clone()
    states = []
    hold = effort.hold

    def spy(hidden_states, loop):
        out = hold(hidden_states, loop)
        states.append((loop, out.clone(), effort._thinking.clone(), effort._closing))
        return out

    # A price in the middle of the bids: some positions stop, some go on.
    bids = []
    take = effort._take_bids

    def set_price(current, previous, correction, point):
        if point == 0:
            mark = effort._mark(current, current - previous)
            gains, _ = effort.depth.forecast(mark, 0)
            bids.append(best_rate(gains, effort.cost, 0))
            effort.price.fill_(bids[0].median())
        take(current, previous, correction, point)

    effort.hold, effort._take_bids = spy, set_price
    try:
        seen, _ = _loops(trained, effort, ids)
    finally:
        del effort.hold, effort._take_bids
        effort.price.copy_(before)
        effort.level = "high"
    stopped = seen["stopped"]
    assert 0 < int((stopped == 2).sum()) < stopped.numel()
    at_two = next(s for loop, s, _, _ in states if loop == 2)
    for loop, held, thinking, closing in states:
        if loop > 2 and not closing and loop < effort.max_loops:
            assert torch.equal(held[stopped == 2], at_two[stopped == 2])
    last = states[-1][1]
    assert not torch.equal(last[stopped == 2], at_two[stopped == 2])


def test_the_dial_orders_the_loops(trained):
    effort = _effort(trained)
    ids = torch.randint(1, 64, (2, 24))
    before = effort.price.clone()
    spent = {}
    try:
        # Bids of about 0 against prices set by hand, so the order is the dial's.
        effort.price.copy_(torch.tensor([1e3, 1e3, -1e3]))
        for level in EFFORT:
            effort.level = level
            spent[level] = _loops(trained, effort, ids)[0]["loops"]
    finally:
        effort.price.copy_(before)
        effort.level = "high"
    assert spent == {"low": 3, "medium": 3, "high": 16, "max": 16}


def test_generation_ends_when_the_tip_is_done(trained):
    effort = _effort(trained)
    ids = torch.randint(1, 64, (1, 24))
    effort.ask(torch.arange(24).view(1, -1), torch.tensor([20]))
    assert effort._asked.nonzero()[:, 1].tolist() == [18, 19]
    # Patches: a position still unfinished at the end of the text is not the tip.
    effort.ask(torch.tensor([[3, 7, 11, 15, 15, 15]]), None)
    assert effort._asked.tolist() == [[False, False, True, True, False, False]]
    effort._asked = None
    with torch.no_grad():
        trained.eval()(input_ids=ids)
    assert effort._asked is None  # spent by the forward it was meant for


def test_without_receipts_the_solve_runs_in_full():
    model = _model().eval()
    effort = _effort(model)
    effort.level = "low"
    ids = torch.randint(1, 64, (1, 16))
    assert _loops(model, effort, ids)[0]["loops"] == 16


def test_at_the_first_step_the_chain_changes_nothing():
    """The maps start at zero, so a new model answers as hinge_exchange does."""
    ids = torch.randint(1, 64, (2, 24))
    priced, plain = _model().eval(), _model(fast_weights="hinge_exchange").eval()
    state = priced.state_dict()
    plain.load_state_dict({k: state[k] for k in plain.state_dict()})
    with torch.no_grad():
        a, b = priced(input_ids=ids).logits, plain(input_ids=ids).logits
    assert torch.allclose(a, b, atol=1e-5)


def test_the_chain_and_the_bids_are_causal(trained):
    effort = _effort(trained)
    with torch.no_grad():
        effort.output.weight.normal_(0.0, 0.3)
    ids = torch.randint(1, 64, (1, 24))
    changed = ids.clone()
    changed[:, 16:] = torch.randint(1, 64, (1, 8))
    for level in ("low", "max"):
        effort.level = level
        # Both run every loop, so only what a position reads can differ.
        a, b = (_loops(trained, effort, x)[1].logits for x in (ids, changed))
        assert torch.allclose(a[:, :16], b[:, :16], atol=1e-4)
    effort.level = "high"


def test_documents_and_padding_pay_nothing():
    effort = Effort(SupportCache(DIM, vocab=64, sets=4), 16).train()
    valid = torch.tensor([[True] * 6 + [False] * 2])
    docs = torch.tensor([[1, 1, 1, 2, 2, 2, 2, 2]])
    marks = [torch.randn(1, 8, DIM + 1)]
    effort._due = {
        "marks": marks,
        "offers": [(torch.zeros(1, 8, 1), torch.full((1, 8, 1), 2.0))],
        "tried": {},
        "states": [torch.randn(1, 8, DIM)] * 2,
        "valid": valid,
        "docs": docs,
        "newcomer": (0, 0, torch.arange(8)),
    }
    bits = torch.tensor([[2.0] * 8, [1.0] * 8])
    effort.settle(lambda states, row: (bits, torch.ones(8, dtype=torch.bool)))
    paid = effort.depth.receipts[0, :8, 0]
    # The last position of a document predicts the next one's first token. Those
    # places hold the mean, here 1; a nan or a padded row would have moved it.
    assert float(effort.depth.gain_mean[0, 0]) == pytest.approx(1.0)
    assert torch.allclose(paid, torch.ones(8))
    assert (
        float(effort.depth.gain_mean[0, 1:].abs().sum()) == 0
    )  # never reached: worth 0


def test_vectors_whose_receipts_come_true_count_for_more():
    torch.manual_seed(0)
    effort = Effort(SupportCache(DIM, vocab=64, sets=2), 4).train()
    effort.cache.length[:] = 1
    effort.depth.known[:] = True
    effort.depth.marks[:, 0, 0] = 1.0  # two vectors no mark can tell apart
    effort.depth.receipts[0, 0] = 1.0
    effort.depth.receipts[1, 0] = -1.0
    effort.depth.gain_square.fill_(1.0)
    effort.depth.updates.fill_(1)
    mark = torch.randn(64, DIM + 1)
    before, _ = effort.depth.forecast(mark, 0)
    for _ in range(20):
        effort.depth.learn({0: mark}, torch.ones(64, 1))
    after, weight = effort.depth.forecast(mark, 0)
    assert effort.depth.error[0, 0] < 0.2 * effort.depth.error[1, 0]
    assert weight[:, 0].mean() > 5 * weight[:, LENGTH].mean()
    assert after.mean() > before.mean() + 0.3


def test_the_forecast_learns_which_positions_gain():
    torch.manual_seed(0)
    effort = Effort(SupportCache(DIM, vocab=64, sets=8), 4).train()
    optimizer = torch.optim.Adam(effort.parameters(), 3e-3)
    for step in range(150):
        mark = torch.randn(64, DIM + 1)
        gains = mark[:, :1].sign()
        if step:
            optimizer.zero_grad()
            loss, readings = effort.depth.learn({0: mark}, gains)
            loss.backward()
            optimizer.step()
            effort._track({f"effort_{k}": v for k, v in readings.items()})
        places = torch.arange(LENGTH)
        effort.cache.length[step % 8] = LENGTH
        everyone = torch.ones(64, dtype=torch.bool)
        effort.depth.remember(step % 8, places, {0: mark}, gains, everyone)
    metrics = effort.get_metrics()
    assert metrics["effort_skill_cache"] > 0.15
    assert metrics["effort_skill_alone"] > 0.15


def test_the_loss_reaches_every_part_and_the_trunk_never_feels_the_forecast():
    model = _model().train()
    effort = _effort(model)
    ids = torch.randint(1, 64, (2, 24))
    for _ in range(2):  # the first grades, then the first receipts
        model(input_ids=ids, labels=_labels(ids)).loss.backward()
    with torch.no_grad():
        effort.output.weight.normal_(0.0, 0.3)
    model.zero_grad()
    reached = {}
    for _ in range(2 * len(CYCLE)):
        ids = torch.randint(1, 64, (2, 24))
        model(input_ids=ids, labels=_labels(ids)).loss.backward()
    for name, parameter in effort.named_parameters():
        if "alone." in name and ".0." not in name:
            continue  # a solve may settle before the later sales
        reached[name] = parameter.grad is not None and bool(parameter.grad.any())
    assert all(reached.values()), reached
    mark = torch.randn(8, effort.depth.look.in_features)
    loss, _ = effort.depth.learn({0: mark}, torch.randn(8, len(effort.points)))
    assert float(loss) == 0 and loss.requires_grad


def test_grading_moves_nothing_the_model_keeps():
    model = _model().train()
    ids = torch.randint(1, 64, (2, 24))
    for _ in range(2):
        model(input_ids=ids, labels=_labels(ids)).loss.backward()
    assert bool((_effort(model).depth.updates > 0).all())
    assert all(m.training for m in model.modules())


def test_the_probe_prices_every_level_and_puts_the_dial_back(trained):
    effort = _effort(trained)
    costs = effort_costs(trained.eval(), torch.randint(1, 64, (2, 24)))
    names = [*PRICED, "misplaced", "unthought"]
    assert set(costs) == {f"val_effort_{name}" for name in names}
    assert all(bool(cost.isfinite()) for cost in costs.values())
    assert costs["val_effort_unthought"].abs() > 0
    assert effort.level == "high" and not effort.blind and not effort.silent
    assert (
        effort_costs(_model(fast_weights="hinge_exchange"), torch.ones(1, 8).long())
        == {}
    )


def test_the_metrics_have_cards(trained):
    import re

    from praxis.metrics import training_metrics as cards

    patterns = re.findall(
        r'r"(\^fast_weights/effort[^"]+)"', open(cards.__file__).read()
    )
    keys = [k for k in trained.decoder.get_metrics() if "/effort_" in k]
    assert len(keys) >= 12
    for key in keys:
        assert any(re.match(p, key) for p in patterns), key


def test_receipts_and_prices_are_saved_with_the_model(trained):
    other = _model()
    other.load_state_dict(trained.state_dict())
    a, b = _effort(trained), _effort(other)
    for name in ("receipts", "marks", "known", "error", "gain_mean"):
        assert torch.equal(getattr(a.depth, name), getattr(b.depth, name))
    assert torch.equal(a.price, b.price)


def test_it_names_what_it_needs():
    with pytest.raises(ValueError, match="equilibrium"):
        _model(halting_type="none")


def test_generation_takes_the_dial():
    from praxis.inference.decode_backend import ModelBackend
    from praxis.inference.prompts import parse_generation_kwargs

    assert parse_generation_kwargs(["effort=low"]) == {"effort": "low"}
    with pytest.raises(ValueError, match="effort"):
        parse_generation_kwargs(["effort=heroic"])
    model = _model().eval()
    backend = ModelBackend(model, None)
    with backend.effort_context("low"):
        assert _effort(model).level == "low"
    assert _effort(model).level == "high"
    plain = ModelBackend(_model(fast_weights="hinge_exchange"), None)
    with pytest.raises(ValueError, match="hinge_effort"):
        with plain.effort_context("low"):
            pass


# --- ladders: work the layers sell beside the loops ----------------------------------


READING = dict(
    attention_type="infini_reach",
    window_size=4,
    num_queries=1,
    kv_mixing="loop_history",
)


@pytest.fixture(scope="module")
def reader():
    """A model that has priced both kinds of depth."""
    model = _model(**READING).train()
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(3 * len(CYCLE)):
        ids = torch.randint(1, 64, (2, 32))
        model(input_ids=ids, labels=_labels(ids)).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    return model


def _reach(model):
    return model.decoder.locals[0].block.attn


def test_a_rung_with_nothing_to_do_is_free_and_gets_no_bid():
    gains = torch.tensor([[1.0, 4.0, 2.0], [1.0, 4.0, 2.0]])
    cost = torch.tensor([[1.0, 1.0, 2.0], [1.0, 0.0, 0.0]])
    bids = rung_bids(gains, cost)
    assert bids[0].tolist() == [2.5, 4.0, 1.0]  # the first is worth it for the second
    assert bids[1].tolist() == [1.0, 0.0, 0.0]


def test_one_price_spends_one_budget_on_both_kinds_of_depth():
    torch.manual_seed(0)
    effort = Effort(SupportCache(DIM, vocab=64, sets=4), 16)
    offers = []
    for point in range(3):
        bids = torch.rand(1, 5000, 3).cummin(-1).values
        if offers:
            bids = torch.minimum(bids, offers[-1][0][..., :1])
        cost = torch.tensor([float(effort.cost[point]), 0.25, 0.5]).expand(1, 5000, 3)
        offers.append((bids, cost))
    effort._reprice(offers, torch.ones(1, 5000, dtype=torch.bool))
    spent = sum(((b > effort.price[1]) * c).sum(-1).mean() for b, c in offers)
    assert float(spent) == pytest.approx(effort._for_sale("medium"), abs=0.02)


def test_a_trial_leaves_no_trace_in_the_solve(reader):
    ids = torch.randint(1, 64, (2, 32))
    effort, before = _effort(reader.train()), {}
    state = {k: v.clone() for k, v in reader.state_dict().items()}
    trials = effort._try_rungs
    for tried in (True, False):
        reader.load_state_dict(state)
        effort._forwards, effort._turn = 0, 1
        effort._try_rungs = trials if tried else (lambda *args: None)
        torch.manual_seed(5)  # the solve starts from noise
        before[tried] = reader(input_ids=ids, labels=_labels(ids)).logits.detach()
    del effort._try_rungs
    reader.load_state_dict(state)
    assert torch.equal(before[True], before[False])


def test_rung_receipts_are_the_bits_the_next_loop_gains(reader):
    """Trying every rung and trying none: the states differ by what was read."""
    effort = _effort(reader.train())
    state = {k: v.clone() for k, v in reader.state_dict().items()}
    caught, settle = {}, effort.settle

    def spy(grade):
        caught.update(effort._due or {})

        def keep(states, row):
            caught["bits"], caught["paid"] = grade(states, row)
            return caught["bits"], caught["paid"]

        return settle(keep)

    effort.settle = spy
    while not caught:  # text the enclave expected stores nothing
        effort._forwards = effort._turn = 0
        ids = torch.randint(1, 64, (2, 32))
        reader(input_ids=ids, labels=_labels(ids))
    del effort.settle
    book, rungs = effort.books["reach"], _reach(reader).rungs
    slot, row, places = caught["newcomer"]
    point, held, _, states = caught["tried"]["reach"]
    assert point == 0 and not held and len(states) == rungs + 1
    bits = caught["bits"][-(rungs + 1) :]
    gains = (bits[:-1] - bits[1:]).t()
    able = caught["paid"][places] & (places >= 8)  # nothing lies beyond the window yet
    stored = book.receipts[slot, : len(places)]
    assert able.any() and torch.allclose(stored[able], gains[places][able], atol=1e-4)
    assert float(gains[:8].abs().max()) < 1e-4
    reader.load_state_dict(state)


def test_positions_read_further_only_by_paying(reader):
    effort, ids = _effort(reader.eval()), torch.randint(1, 64, (2, 32))
    before, spent = effort.price.clone(), {}
    attention = _reach(reader)
    order = attention.order
    try:
        for name, price in (("dear", 1e3), ("free", -1e3)):
            effort.price.fill_(price)
            effort.level, orders = "medium", []
            attention.order = lambda bought: (orders.append(bought), order(bought))[1]
            _loops(reader, effort, ids)
            spent[name] = torch.stack(orders)
    finally:
        del attention.order
        effort.price.copy_(before)
        effort.level = "high"
    assert int(spent["dear"].sum()) == 0
    # 32 positions in segments of 4: the last has six segments behind its window.
    assert spent["free"][0, 0, [0, 7, 8, 12, 31]].tolist() == [0, 0, 2, 3, 4]
    assert attention.shelf is None and not attention.on_sale


def test_a_first_look_and_a_second_are_kept_apart(reader):
    """Replacing what is held is worth less, and must not drag the first look down."""
    effort = _effort(reader.train())
    state = {k: v.clone() for k, v in reader.state_dict().items()}
    assert len(effort.books["reach"].updates) == 2 * len(effort.points) - 1
    pages = set()
    for turn in (1, 4):  # the second sale: on an empty shelf, then on a full one
        before = effort.books["reach"].updates.clone()
        while torch.equal(before, effort.books["reach"].updates):
            effort._forwards, effort._turn = 0, turn
            effort._reached = len(effort.points)
            ids = torch.randint(1, 64, (2, 32))
            reader(input_ids=ids, labels=_labels(ids))
        pages.add(int((effort.books["reach"].updates - before).argmax()))
    reader.load_state_dict(state)
    assert pages == {1, len(effort.points)}


def test_the_two_depths_stay_causal(reader):
    effort, ids = _effort(reader.eval()), torch.randint(1, 64, (1, 32))
    changed = ids.clone()
    changed[:, 20:] = torch.randint(1, 64, (1, 12))
    for level in ("low", "max"):
        effort.level = level
        a, b = (_loops(reader, effort, x)[1].logits for x in (ids, changed))
        assert torch.allclose(a[:, :20], b[:, :20], atol=1e-4)
    effort.level = "high"


def test_the_market_reaches_the_reader_and_its_ledger():
    model = _model(**READING).train()
    for _ in range(6 * len(CYCLE)):
        ids = torch.randint(1, 64, (2, 32))
        model(input_ids=ids, labels=_labels(ids)).loss.backward()
    book = _effort(model).books["reach"]
    for part in (book, _reach(model)):
        for name, parameter in part.named_parameters():
            if "head_scales" in name:
                continue  # only used by encodings that mix scales
            if "alone." in name and not book.updates[int(name.split(".")[1])] > 1:
                continue  # too few trials at this sale to have scored one
            assert parameter.grad is not None and parameter.grad.any(), name


def test_the_probe_and_the_cards_cover_the_ladder(reader):
    import re

    from praxis.metrics import training_metrics as cards

    costs = effort_costs(reader.eval(), torch.randint(1, 64, (2, 32)))
    for name in ("val_effort_reach_none", "val_effort_reach_first"):
        assert name in cards.TRAINING_METRIC_REGISTRY and costs[name].isfinite()
    assert _reach(reader).limit is None
    patterns = re.findall(
        r'r"(\^fast_weights/effort[^"]+)"', open(cards.__file__).read()
    )
    keys = [k for k in reader.decoder.get_metrics() if "/effort_reach" in k]
    assert len(keys) >= 16
    for key in keys:
        assert any(re.match(p, key) for p in patterns), key


def test_anything_can_be_put_up_for_sale():
    """The interface, with a ladder that is no attention at all."""

    class Extra(Ladder, torch.nn.Module):
        ladder, rungs = "extra", 2

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(DIM, DIM))
            self.orders = []

        def price_list(self, valid, docs):
            return valid.unsqueeze(-1) * torch.tensor([DIM**2, 2.0 * DIM**2])

        def order(self, bought):
            self.orders.append(bought)

    extra = Extra()
    cache = SupportCache(DIM, vocab=64, sets=4, exchange=True)
    cache.converse = lambda states: (None, torch.zeros_like(states), None, None)
    effort = Effort(cache, 8, [extra]).eval()
    states = torch.randn(3, 1, 6, DIM)
    effort.begin(states[0], None, None)
    assert effort._costs["extra"][0, 0].tolist() == [1.0, 2.0]  # in loops
    effort.sell(states[1], 1, False)
    effort.sell(states[2], 2, False)
    assert extra.on_sale and extra.orders[0].eq(2).all()  # no prices yet: everything
    effort.release(states[2])
    assert not extra.on_sale
