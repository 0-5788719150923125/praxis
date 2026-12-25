"""Tests for praxis/fast_weights/hinge_weights/cache.py: support vectors that outlive their
document, kept with the text that made them and priced by what they do."""

import torch

from praxis import PraxisConfig, PraxisForCausalLM
from praxis.fast_weights.hinge_weights.cache import (
    LENGTH,
    SPAN,
    SupportCache,
    effective_count,
)
from praxis.metrics.fast_weights_probe import fast_weights_costs

DIM = 32


def _cache(sets=4, opened=True):
    torch.manual_seed(0)
    cache = SupportCache(DIM, vocab=64, sets=sets).train()
    if opened:
        with torch.no_grad():
            cache.output.weight.normal_(0.0, 0.3)
    return cache


def _step(cache, surprise, ids=None, blocks=None, backward=False, states=None):
    """One trained forward whose positions surprised the enclave by ``surprise``."""
    batch, graded = surprise.shape
    ids = torch.randint(0, 64, (batch, graded + 1)) if ids is None else ids
    ends = torch.arange(graded + 1).expand(batch, -1)
    states = torch.randn(batch, graded + 1, DIM) if states is None else states
    cache.hold_text(ids, ends, blocks)
    cache.begin()
    out = cache(states, record=True)
    loss = cache.loss()
    cache.observe(
        states[:, :-1],
        torch.randn(batch, graded, DIM),
        torch.rand(batch, graded),
        surprise,
        torch.ones(batch, graded, dtype=torch.bool),
        None if blocks is None else blocks[:, :-1],
    )
    cache.release()
    if backward:
        (out.square().mean() + loss).backward()
    return out, loss, ids


def _model(**overrides):
    torch.manual_seed(0)
    fields = dict(
        vocab_size=64,
        hidden_size=DIM,
        embed_size=DIM,
        num_heads=4,
        depth=4,
        num_layers=1,
        decoder_type="sequential",
        block_type="transformer",
        attention_type="self_attention",
        halting_type="equilibrium",
        fast_weights="hinge_cached",
    )
    fields.update(overrides)
    return PraxisForCausalLM(PraxisConfig(**fields))


def test_a_set_is_as_long_as_its_document_was_surprising():
    cache = _cache()
    for count in (2, 5, 44):
        surprise = torch.zeros(1, 48)
        surprise[0, 3 : 3 + count] = torch.linspace(2.0, 3.0, count)
        _step(cache, surprise)
    assert cache.length[cache.born.argsort()].tolist() == [0, 2, 5, LENGTH]
    surprise = torch.zeros(1, 48)
    surprise[0, 0] = 9.0  # one vector is not a set
    _step(cache, surprise)
    assert int(cache.admitted) == 3


def test_a_member_keeps_the_text_that_ends_with_what_was_missed():
    cache = _cache()
    blocks = torch.zeros(1, 41, dtype=torch.long)
    blocks[0, 30:] = 1
    surprise = torch.zeros(1, 40)
    surprise[0, [32, 35]] = 2.0  # both in the second document
    _, _, ids = _step(cache, surprise, blocks=blocks)
    slot = int(cache.born.argmax())
    for member, place in enumerate((33, 36)):
        text = cache.text[slot, member]
        assert text[text >= 0].tolist() == ids[0, 30 : place + 1].tolist()
        assert len(text) == SPAN


def test_one_set_never_mixes_documents():
    cache = _cache()
    blocks = (torch.arange(41) >= 20).long().view(1, -1)
    ids = torch.arange(41).view(1, -1)
    _step(cache, torch.full((1, 40), 2.0), ids=ids, blocks=blocks)
    assert int(cache.length.max()) <= 21
    text = cache.text[int(cache.born.argmax())]
    kept = text[text >= 0]
    assert (kept < 20).all() or (kept >= 20).all()


def test_no_gradient_reaches_what_is_stored_and_the_meaning_trains():
    cache = _cache()
    surprise = torch.full((2, 12), 2.0)
    _step(cache, surprise)
    states = torch.randn(2, 13, DIM, requires_grad=True)
    _, loss, _ = _step(cache, surprise, states=states)
    loss.backward()
    assert states.grad is None  # the text's loss stops at the cache
    assert cache.member.weight.grad.abs().sum() > 0
    assert cache.spell.weight.grad.abs().sum() > 0
    assert cache.query.weight.grad is None
    assert not cache.values.requires_grad


def test_the_texts_loss_is_not_reported():
    _, loss, _ = _step(_cache(), torch.full((1, 12), 2.0))
    assert loss.requires_grad and loss.item() == 0.0


def test_the_map_learns_what_the_vectors_mean():
    cache = _cache()
    for _ in range(4):
        _step(cache, torch.full((1, 24), 2.0))
    optimizer = torch.optim.Adam(cache.parameters(), 3e-3)
    for _ in range(150):
        cache.begin()
        loss = cache.loss()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert float(cache._spelled[0]) > 0.9


def test_an_empty_cache_and_an_unopened_one_add_nothing():
    for cache in (_cache(), _cache(opened=False)):
        out, loss, _ = _step(cache, torch.full((1, 12), 2.0))
        assert out.abs().sum() == 0 and loss.isfinite()
    out, _, _ = _step(cache, torch.full((1, 12), 2.0))
    assert out.abs().sum() == 0 and int(cache.length.max()) > 0


def test_the_price_is_the_loss_gained_by_losing_the_set():
    """First order: shrink one set's weight a little and compare."""
    cache = _cache(sets=2).double()
    for _ in range(2):
        _step(cache, torch.full((1, 12), 2.0), states=torch.randn(1, 13, DIM).double())
    states = torch.randn(1, 13, DIM).double()
    target = torch.randn(1, 13, DIM).double()
    cache._owed = None
    cache.begin()
    weights = []
    real = cache._bill
    cache._bill = lambda weight, born: weights.append(weight) or real(weight, born)
    ((cache(states, record=True) - target) ** 2).sum().backward()
    owed = cache._owed.clone()
    # The same output written out, as a function of one scale per set.
    scale = torch.ones(2, dtype=torch.double, requires_grad=True)
    meanings = cache._meanings.detach()
    state = states / states.square().mean(-1, keepdim=True).sqrt()
    q = torch.nn.functional.normalize(cache.query(state), dim=-1)
    k = torch.nn.functional.normalize(cache.key(meanings), dim=-1)
    inside = (DIM**0.5 * torch.einsum("btd,kid->btki", q, k)).masked_fill(
        ~cache._live, float("-inf")
    )
    read = torch.einsum("btki,kid->btkd", inside.softmax(-1), meanings)
    mix = (weights[0] * scale).unsqueeze(-1) * read
    ((cache.output(mix.sum(2)) - target) ** 2).sum().backward()
    assert torch.allclose(owed.double(), -scale.grad, rtol=1e-3, atol=1e-5)


def test_the_cheapest_set_leaves_and_a_dear_one_endures():
    cache = _cache(sets=3)
    surprise = torch.full((1, 12), 2.0)
    for _ in range(3):
        _step(cache, surprise)
    dear = int(cache.born.argmin())
    cache.price[:] = 0.0
    cache.price[dear] = 5.0
    kept = cache.values[dear].clone()
    for _ in range(6):
        _step(cache, surprise)
    assert torch.equal(cache.values[dear], kept)
    assert int(cache.born[dear]) == 1 and int(cache.admitted) == 9


def test_a_refilled_slot_is_not_billed_for_its_last_tenant():
    cache = _cache(sets=1)
    surprise = torch.full((1, 12), 2.0)
    _step(cache, surprise)
    _step(cache, surprise, backward=True)  # the only slot is refilled before backward
    assert cache._owed.abs().sum() == 0


def test_only_training_fills_the_cache():
    model = _model().eval()
    ids = torch.randint(1, 64, (2, 24))
    with torch.no_grad():
        model(input_ids=ids)
    cache = model.decoder.fast_weights.cache
    assert int(cache.admitted) == 0
    model.train()
    for _ in range(4):
        model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
    assert int(cache.admitted) > 0
    admitted = int(cache.admitted)
    model.eval()
    with torch.no_grad():
        model(input_ids=ids)
    assert int(cache.admitted) == admitted
    metrics = model.decoder.get_metrics()
    assert metrics["fast_weights/cache_sets"] == min(admitted, cache.sets)
    assert "fast_weights/cache_spelled_new" in metrics


def test_the_cached_read_is_causal_and_the_probe_prices_it():
    model = _model().train()
    ids = torch.randint(1, 64, (2, 24))
    for _ in range(5):
        model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
    cache = model.decoder.fast_weights.cache
    assert int((cache.length > 0).sum()) >= 2
    with torch.no_grad():
        cache.output.weight.normal_(0.0, 0.5)
    states = torch.randn(1, 10, DIM)
    changed = states.clone()
    changed[:, 6:] += 1.0
    cache.begin()
    with torch.no_grad():
        a, b = cache(states, False), cache(changed, False)
    cache.release()
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-6)
    assert not torch.allclose(a[:, 6:], b[:, 6:])
    costs = fast_weights_costs(model.eval(), ids)
    for name in ("cache", "cache_shuffled"):
        assert costs[f"val_fast_weights_{name}"].abs() > 0
    assert not cache.off and not cache.shuffled


def test_the_cache_is_saved_with_the_model():
    cache = _cache()
    for _ in range(3):
        _step(cache, torch.full((1, 12), 2.0))
    other = _cache()
    other.load_state_dict(cache.state_dict())
    states = torch.randn(1, 9, DIM)
    outputs = []
    for module in (cache, other):
        module.begin()
        outputs.append(module(states, False))
        module.release()
    assert outputs[0].abs().sum() > 0 and torch.equal(*outputs)


# --- the exchange ---------------------------------------------------------------


def _talker(sets=4, filled=4):
    torch.manual_seed(0)
    cache = SupportCache(DIM, vocab=64, sets=sets, exchange=True).train()
    with torch.no_grad():
        cache.output.weight.normal_(0.0, 0.3)
    for _ in range(filled):
        _step(cache, torch.full((1, 12), 2.0))
    return cache


def test_one_hop_of_both_sides_is_two_conversations_interleaved(monkeypatch):
    """The outer vector after two hops depends on who opened only through its own
    chain: change the cache's opening and the backbone's chain does not move."""
    import praxis.fast_weights.hinge_weights.cache as module

    cache = _talker()
    monkeypatch.setattr(module, "TOLERANCE", 0.0)
    monkeypatch.setattr(module, "HOPS", 2)
    opening = torch.randn(3, DIM)
    cache.begin()
    outer = cache.converse(opening)[0]
    # The backbone's chain by hand: it opens, the cache hears, the backbone answers.
    first = module._unit_rms(opening)
    keys = torch.nn.functional.normalize(cache.look(cache._wholes), dim=-1)
    near = (
        DIM**0.5 * torch.nn.functional.normalize(cache.look(first), dim=-1) @ keys.t()
    )
    near = torch.cat([near, torch.zeros(3, 1)], -1).softmax(-1)[:, :-1]
    heard = module._unit_rms(cache.turn(first) + near @ cache._wholes)
    assert torch.allclose(outer, module._unit_rms(cache.turn(heard) + first), atol=1e-5)


def test_a_settled_exchange_does_not_care_who_opened():
    cache = _talker()
    with torch.no_grad():  # a gentle shared function settles
        cache.turn[2].weight.mul_(0.2)
        cache.look.weight.zero_()
    cache.begin()
    talk = cache.converse(torch.randn(5, DIM))[2]
    assert talk["exchange_settled"] == 1.0
    assert talk["exchange_gap"] < 0.01 < talk["exchange_gap_first"]
    assert talk["exchange_hops"] < 8


def test_later_hops_look_wider():
    cache = _talker(sets=16, filled=16)
    cache.begin()
    talk = cache.converse(torch.randn(32, DIM))[2]
    assert talk["exchange_breadth"] > talk["exchange_breadth_first"]


def test_a_closed_set_cannot_answer():
    cache = _talker()
    closed = torch.zeros(6, 4, dtype=torch.bool)
    closed[:, 1] = True
    opening = torch.randn(6, DIM)
    cache.begin()
    a = cache.converse(opening, closed)[1]
    cache._wholes = cache._wholes.clone()
    cache._wholes[1] = torch.randn(DIM)
    assert torch.allclose(a, cache.converse(opening, closed)[1], atol=1e-6)
    assert not torch.allclose(a, cache.converse(opening)[1], atol=1e-3)


def test_rehearsal_trains_the_shared_function_and_nothing_outside():
    cache = _talker()
    states = torch.randn(1, 13, DIM, requires_grad=True)
    _, loss, _ = _step(cache, torch.full((1, 12), 2.0), states=states)
    loss.backward()
    assert states.grad is None and loss.item() == 0.0
    for part in (cache.turn[0], cache.look, cache.member):
        assert part.weight.grad.abs().sum() > 0


def test_rehearsal_learns_a_rule_the_sets_share():
    """Corrections that are a fixed function of the state can be answered for a set
    that is closed, in both directions."""
    cache = _talker(sets=8, filled=8)
    rule = torch.linalg.qr(torch.randn(DIM, DIM)).Q
    with torch.no_grad():
        cache.values[..., DIM : 2 * DIM] = cache.values[..., :DIM] @ rule
    optimizer = torch.optim.Adam(cache.parameters(), 3e-3)
    for _ in range(250):
        cache.begin()
        loss = cache.rehearse()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert (cache._rehearsed > 0.3).all(), cache._rehearsed


def test_the_exchange_is_causal_and_the_model_trains_with_it():
    model = _model(fast_weights="hinge_exchange").train()
    ids = torch.randint(1, 64, (2, 24))
    for _ in range(4):
        model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
    cache = model.decoder.fast_weights.cache
    with torch.no_grad():
        cache.output.weight.normal_(0.0, 0.5)
    states = torch.randn(1, 10, DIM)
    changed = states.clone()
    changed[:, 6:] += 1.0
    cache.begin()
    with torch.no_grad():
        a, b = cache(states, False), cache(changed, False)
    cache.release()
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-5)
    metrics = model.decoder.get_metrics()
    for name in ("exchange_hops", "exchange_gap", "exchange_hears_state"):
        assert f"fast_weights/{name}" in metrics
    costs = fast_weights_costs(model.eval(), ids)
    assert costs["val_fast_weights_exchange"].abs() > 0


# --- what the dashboard sees -----------------------------------------------------


def test_patterns_are_counted_by_direction():
    one = torch.randn(1, DIM)
    assert abs(float(effective_count(one.repeat(9, 1))) - 1.0) < 1e-3
    assert abs(float(effective_count(torch.eye(DIM)[:7])) - 7.0) < 1e-3
    assert abs(float(effective_count(torch.eye(DIM).repeat(3, 1))) - DIM) < 1e-2


def test_ejections_are_reported():
    cache = _cache(sets=3)
    for _ in range(5):
        _step(cache, torch.full((1, 12), 2.0))
    metrics = cache.get_metrics()
    assert len(cache._ejected) == 2
    assert metrics["cache_ejected_age"] == 3.0
    assert "cache_patterns_sets" in metrics


def test_the_world_says_nothing_about_the_text_but_its_kind():
    import json

    torch.manual_seed(0)
    cache = SupportCache(DIM, vocab=264, sets=5, byte_offset=4).train()
    ids = torch.tensor([[ord(c) + 4 for c in "pay 1234 to bob"]])
    for _ in range(7):
        _step(cache, torch.full((1, 14), 2.0), ids=ids)
    world = cache.dashboard_snapshots()["support_constellation"]
    json.dumps(world)
    assert len(world["sets"]) == 5 and len(world["ejected"]) == 2
    assert set(world["sets"][0]) == {
        "id",
        "at",
        "price",
        "use",
        "age",
        "kinds",
        "members",
    }
    letters, digits, space, rest = world["sets"][0]["kinds"]
    assert letters > digits > 0 and abs(letters + digits + space + rest - 1) < 0.01
    for place in world["sets"]:
        assert abs(sum(v * v for v in place["at"]) - 1) < 0.01


def test_the_world_does_not_spin_between_looks():
    cache = _cache(sets=8)
    for _ in range(8):
        _step(cache, torch.full((1, 12), 2.0))
    a = cache.dashboard_snapshots()["support_constellation"]["sets"]
    b = cache.dashboard_snapshots()["support_constellation"]["sets"]
    for x, y in zip(a, b):
        assert max(abs(p - q) for p, q in zip(x["at"], y["at"])) < 1e-3


def test_what_every_set_says_is_taken_out():
    cache = _talker()
    with torch.no_grad():
        cache.meaning.bias.add_(50.0)  # a loud thing all of them say
    cache.begin()
    assert float(effective_count(cache._wholes.detach())) > 2.0


def test_rehearsal_teaches_the_two_conversations_to_agree():
    cache = _talker(sets=8, filled=8)
    cache.turn[2].weight.data.mul_(4.0)
    opening = torch.randn(16, DIM)
    cache.begin()
    before = cache.converse(opening)[2]["exchange_gap"]
    optimizer = torch.optim.Adam(cache.parameters(), 3e-3)
    for _ in range(80):
        cache.begin()
        optimizer.zero_grad()
        cache.rehearse().backward()
        optimizer.step()
    cache.begin()
    assert cache.converse(opening)[2]["exchange_gap"] < 0.5 * before


# --- regraded ---------------------------------------------------------------------


def _fitted_enclave(seed=0):
    from praxis.fast_weights.enclave import Enclave

    torch.manual_seed(seed)
    enclave = Enclave(DIM, 4)
    with torch.no_grad():
        enclave.weight.normal_()
        enclave.mean_state.normal_()
        enclave.mean_answer.normal_(0.0, 0.1)
        enclave.mean_answer[-1] = 0.3
        enclave.verdict_square.fill_(0.2)
        enclave.updates.fill_(1)
    return enclave


def test_a_regrade_is_the_grade_on_the_straight_line():
    """Given every input a position had seen, regrading it says what grading it did."""
    enclave = _fitted_enclave()
    length = 12
    states = torch.randn(1, length, DIM)
    answer = torch.nn.functional.normalize(torch.randn(1, length, DIM), dim=-1)
    seen = torch.ones(length - 1, length, dtype=torch.bool).tril().unsqueeze(0)
    graded = torch.ones(1, length - 1, dtype=torch.bool)
    grades = enclave.grade(states, answer, seen, graded, record=False)
    surprise = enclave.surprise(grades, graded)[0]
    for s in (3, 7, 10):
        again = enclave.regrade(states[:, s], answer[:, s + 1], answer[:, : s + 1])
        assert torch.allclose(again, surprise[s : s + 1], atol=1e-5), s


class _Grader(torch.nn.Module):
    """Surprise = the first coordinate of the stored next input."""

    def __init__(self):
        super().__init__()
        self.register_buffer("updates", torch.ones(1))

    def regrade(self, state, truth, rivals):
        return truth[:, 0]


def _regraded_step(cache, surprise, mark):
    batch, graded = surprise.shape
    states = torch.randn(batch, graded + 1, DIM)
    answer = torch.randn(batch, graded + 1, DIM)
    answer[..., 0] = mark
    seen = torch.ones(graded, graded + 1, dtype=torch.bool).tril().expand(batch, -1, -1)
    cache.hold_text(
        torch.randint(0, 64, (batch, graded + 1)),
        torch.arange(graded + 1).expand(batch, -1),
        None,
    )
    cache.begin()
    cache(states, record=True)
    cache.observe(
        states[:, :-1],
        torch.randn(batch, graded, DIM),
        torch.rand(batch, graded),
        surprise,
        torch.ones(batch, graded, dtype=torch.bool),
        None,
        answer=answer,
        seen=seen,
    )
    cache.release()


def test_a_regraded_cache_admits_by_the_line_it_keeps_by():
    """A document's bend is gone when the document is; the unbent surprise is what a
    regrade can see again."""
    from praxis.fast_weights.enclave import Enclave

    torch.manual_seed(0)
    enclave = _fitted_enclave()
    bent = Enclave(DIM, 4, bend=True)
    bent.load_state_dict(enclave.state_dict(), strict=False)
    with torch.no_grad():
        bent.precision.copy_(torch.eye(DIM))
    length = 12
    states = torch.randn(1, length, DIM)
    answer = torch.nn.functional.normalize(torch.randn(1, length, DIM), dim=-1)
    seen = torch.ones(length - 1, length, dtype=torch.bool).tril().unsqueeze(0)
    graded = torch.ones(1, length - 1, dtype=torch.bool)
    straight = enclave.grade(states, answer, seen, graded, record=False)
    grades = bent.grade(states, answer, seen, graded, record=False)
    assert torch.equal(grades.unbent, straight.verdict)
    assert not torch.equal(grades.verdict, grades.unbent)
    assert torch.allclose(
        bent.surprise(grades, graded, unbent=True), enclave.surprise(straight, graded)
    )


def test_the_set_that_surprises_least_now_leaves():
    torch.manual_seed(0)
    cache = SupportCache(DIM, vocab=64, sets=4, regrade=True).train()
    cache.grader = [_Grader()]
    surprise = torch.zeros(1, 20)
    surprise[0, 2:8] = 2.0
    for mark in (5.0, 1.0, 9.0, 3.0):
        _regraded_step(cache, surprise, mark)
    with torch.no_grad():
        # The price rule would let the most surprising set go.
        cache.price.copy_(torch.tensor([0.0, 2.0, -1.0, 1.0]))
    _regraded_step(cache, surprise, 7.0)
    marks = sorted(float(cache.truth[k, 0, 0]) for k in range(4))
    assert marks == [3.0, 5.0, 7.0, 9.0]  # the set marked 1 left
    metrics = cache.get_metrics()
    assert metrics["cache_surprise_ejected"] == 1.0
    assert metrics["cache_surprise_new"] == 5.0  # the mean of all five newcomers
    assert metrics["cache_ejected_price_rank"] == 1.0  # the dearest went
    for key in ("cache_surprise_held", "cache_rules_agree"):
        assert key in metrics, key


def test_a_regraded_member_keeps_what_the_enclave_needs():
    torch.manual_seed(0)
    cache = SupportCache(DIM, vocab=64, sets=2, regrade=True).train()
    cache.grader = [_Grader()]
    surprise = torch.zeros(1, 20)
    surprise[0, 4:7] = 2.0
    _regraded_step(cache, surprise, 2.0)
    slot = int(cache.born.argmax())
    count = int(cache.length[slot])
    assert count == 3
    assert (cache.truth[slot, :count, 0] == 2.0).all()
    assert cache.graded_from[slot, :count].abs().sum() > 0
    assert cache.rivals[slot, :count].abs().sum() > 0
    assert cache.rivals[slot, count:].abs().sum() == 0


def test_a_regraded_model_trains_and_reports_both_rules():
    model = _model(
        fast_weights="hinge_regraded",
        attention_type="self_attention",
        depth=8,
    ).train()
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    seen = {}
    for _ in range(12):
        ids = torch.randint(0, 64, (2, 48))
        model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        seen.update(model.decoder.get_metrics())
    cache = model.decoder.fast_weights.cache
    assert cache.regrade and cache.grader[0] is model.decoder.fast_weights.enclave
    assert int(cache.admitted) > 0 and "fast_weights/cache_surprise_new" in seen


def _novel_step(cache, corrections):
    """One trained forward whose document's positions all surprised the enclave,
    each with the given correction ``[N, DIM]``."""
    count = len(corrections)
    surprise = torch.full((1, count), 2.0)
    states = torch.randn(1, count + 1, DIM)
    cache.hold_text(
        torch.randint(0, 64, (1, count + 1)),
        torch.arange(count + 1).expand(1, -1),
        None,
    )
    cache.begin()
    cache(states, record=True)
    cache.loss()
    cache.observe(
        states[:, :-1],
        corrections.unsqueeze(0),
        torch.rand(1, count),
        surprise,
        torch.ones(1, count, dtype=torch.bool),
        None,
    )
    cache.release()


def _held(cache):
    """Every held member's correction, ``[N, DIM]``."""
    return cache.values[cache.members()][:, DIM : 2 * DIM]


def _plane(first):
    """Three directions a third of a turn apart, in the plane of two basis vectors."""
    turns = torch.tensor([0.0, 2.0, 4.0]) * torch.pi / 3
    rows = torch.zeros(3, DIM)
    rows[:, first], rows[:, first + 1] = turns.cos(), turns.sin()
    return rows


def _novel(sets=4):
    torch.manual_seed(0)
    return SupportCache(DIM, vocab=64, sets=sets, novelty=True).train()


def test_a_copy_leaves_and_what_only_one_row_says_stays():
    from praxis.fast_weights.hinge_weights.cache import NOVEL, irreplaceable

    basis = torch.eye(DIM)
    rows = torch.stack([basis[0], basis[0], basis[1], basis[2], basis[3]])
    keep, leverage = irreplaceable(rows)
    assert keep.tolist() == [False, True, True, True, True]
    assert (leverage[keep] >= NOVEL).all()
    # Three rows a third of a turn apart in a plane: each is two thirds its own.
    keep, leverage = irreplaceable(_plane(0))
    assert keep.all() and torch.allclose(leverage, torch.full((3,), 2 / 3), atol=0.01)


def test_a_newcomer_the_cache_already_holds_is_refused():
    cache = _novel()
    basis = torch.eye(DIM)
    _novel_step(cache, basis[:4])
    _novel_step(cache, basis[:2])
    assert int(cache.members().sum()) == 4 and int((cache.length > 0).sum()) == 1
    metrics = cache.get_metrics()
    assert metrics["cache_refused"] == 0.5
    assert metrics["cache_members"] == 4.0


def test_members_the_newcomer_can_stand_in_for_leave_and_a_set_too_small_goes():
    cache = _novel()
    basis = torch.eye(DIM)
    _novel_step(cache, torch.stack([basis[0], basis[2]]))
    # Two directions that between them say the first member, and each more.
    diagonals = torch.stack([basis[0] + basis[1], basis[0] - basis[1]]) / 2**0.5
    _novel_step(cache, torch.cat([diagonals, basis[4:5]]))
    held = _held(cache)
    assert len(held) == 3 and int((cache.length > 0).sum()) == 1
    assert (held[:, 1].abs() > 1).sum() == 2 and held[:, 4].abs().sum() > 0
    # The first set kept one member, so it left with it.
    assert held[:, 2].abs().sum() == 0
    assert cache.get_metrics()["cache_pruned"] == 0.5


def test_a_full_cache_makes_room_only_for_something_more_novel():
    cache = _novel(sets=2)
    basis = torch.eye(DIM)
    _novel_step(cache, basis[:4])
    _novel_step(cache, _plane(4))
    # Wholly its own, where the plane's members are two thirds their own.
    _novel_step(cache, basis[8:12])
    assert int(cache.members().sum()) == 8
    # As novel as both sets held: there is no room for it.
    _novel_step(cache, basis[12:16])
    held = _held(cache).abs().argmax(-1).sort().values
    assert held.tolist() == [0, 1, 2, 3, 8, 9, 10, 11]
    metrics = cache.get_metrics()
    assert abs(metrics["cache_novelty_ejected"] - 2 / 3) < 0.01
    assert metrics["cache_refused"] == 0.25


def test_a_novel_cache_never_holds_what_the_rest_can_stand_in_for():
    from praxis.fast_weights.hinge_weights.cache import FEWEST, NOVEL, irreplaceable

    cache = _novel(sets=8)
    for _ in range(30):
        _novel_step(cache, torch.randn(int(torch.randint(2, 12, ())), DIM))
    keep, leverage = irreplaceable(_held(cache))
    assert keep.all() and (leverage >= NOVEL).all()
    # Leverages sum to at most the hidden size.
    assert int(cache.members().sum()) <= 2 * DIM
    counts = cache.members().sum(-1)
    assert ((counts == 0) | (counts >= FEWEST)).all()
    metrics = cache.get_metrics()
    for key in ("cache_novelty_held", "cache_novelty_age", "cache_rules_agree"):
        assert key in metrics, key


def test_a_member_that_left_is_neither_read_nor_drawn_nor_drawn_on_the_world():
    cache = _novel()
    with torch.no_grad():
        cache.output.weight.normal_(0.0, 0.3)
    basis = torch.eye(DIM)
    for first in range(0, 16, 4):
        _novel_step(cache, basis[first : first + 4])
    slot = int(cache.born.argmax())
    with torch.no_grad():
        cache.dropped[slot, 0] = True
    states = torch.randn(1, 6, DIM)
    cache.hold_text(torch.randint(0, 64, (1, 6)), torch.arange(6).expand(1, -1), None)
    cache.begin()
    before = cache(states, record=False)
    with torch.no_grad():
        cache.values[slot, 0] = 1e3
    cache.begin()
    assert torch.allclose(before, cache(states, record=False))
    # The set that draws on it draws only its members, from the first, cycling.
    meanings = cache._meanings
    taker = int(cache.length.nonzero().flatten().tolist().index(slot) + 1) % 4
    drawn = cache._another_sets(meanings)[taker, :4]
    assert torch.equal(drawn, meanings[slot, [1, 2, 3, 1]])
    world = cache.dashboard_snapshots()["support_constellation"]
    assert sorted(len(s["members"]) for s in world["sets"]) == [3, 4, 4, 4]


def test_a_novel_model_trains_and_reports_its_rule():
    model = _model(
        fast_weights="hinge_novel",
        attention_type="self_attention",
        depth=8,
    ).train()
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    seen = {}
    for _ in range(12):
        ids = torch.randint(0, 64, (2, 48))
        model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        seen.update(model.decoder.get_metrics())
    cache = model.decoder.fast_weights.cache
    assert cache.novelty and not cache.regrade
    assert int(cache.admitted) > 0 and "fast_weights/cache_members" in seen
