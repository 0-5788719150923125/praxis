"""Tests for praxis/fast_weights/hinge_weights/ghosts.py: what the cache answers has to beat itself
in the wrong seats."""

import re

import pytest
import torch

from praxis import PraxisConfig, PraxisForCausalLM
from praxis.fast_weights.hinge_weights.cache import SupportCache
from praxis.fast_weights.hinge_weights.ghosts import (
    EDITED,
    PLAIN,
    VERSIONS,
    GhostJudge,
    ghost_units,
)
from praxis.metrics.fast_weights_probe import fast_weights_costs
from praxis.metrics.training_metrics import (
    COMPOSITE_METRIC_REGISTRY,
    TRAINING_METRIC_REGISTRY,
)

DIM = 32
READINGS = {
    *(f"ghosts_win_{name}" for name in ("plain", "edited", "ghost")),
    *(f"ghosts_truth_{name}" for name in ("plain", "edited", "ghost", "picked")),
    "ghosts_passed_size",
    "ghosts_edit_size",
    "ghosts_seats",
    "ghosts_state",
}


def _unit(x):
    return x / x.square().mean(-1, keepdim=True).sqrt()


def _judge():
    torch.manual_seed(0)
    return GhostJudge(DIM)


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
        fast_weights="hinge_ghosted",
    )
    fields.update(overrides)
    return PraxisForCausalLM(PraxisConfig(**fields))


@pytest.fixture(scope="module")
def trained():
    """A model with several sets in its cache and an output map that left zero."""
    model = _model().train()
    optimizer = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(24):
        ids = torch.randint(1, 64, (2, 32))
        model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    assert int(model.decoder.fast_weights.cache.admitted) > 2
    return model


def test_the_units_close_on_themselves_up_to_sign():
    units = ghost_units()
    assert torch.equal(units[0], torch.eye(4))
    for a in units:
        for b in units:
            product = a @ b
            assert any(
                torch.equal(product, s * unit) for unit in units for s in (1, -1)
            )


def test_a_ghost_is_the_same_numbers_at_a_right_angle():
    judge, x = _judge(), torch.randn(5, DIM)
    plain, edited, *ghosts = judge.versions(torch.randn(5, DIM), _unit(x)).unbind(-2)
    assert torch.allclose(edited, plain, atol=1e-6)  # the edit starts as no change
    for i, ghost in enumerate(ghosts):
        assert torch.allclose(
            ghost.abs().sort(-1).values, plain.abs().sort(-1).values, atol=1e-6
        )
        for other in (plain, *ghosts[:i]):
            assert (ghost * other).sum(-1).abs().max() < 1e-4


def test_a_sure_judge_passes_one_version_whole_and_an_unsure_one_little():
    judge, answer = _judge(), _unit(torch.randn(2, 6, DIM))
    state = torch.randn(2, 6, DIM)
    judge.score = lambda s, v: torch.tensor([3.0, 0.0, 0.0, 0.0, 0.0]).expand(2, 6, 5)
    assert torch.allclose(judge(state, answer, False), answer)
    judge.score = lambda s, v: torch.zeros(2, 6, 5)
    little = judge(state, answer, True).square().mean(-1).sqrt()
    assert torch.allclose(little, torch.full((2, 6), (4 + 3) ** 0.5 / 5), atol=1e-5)
    assert judge.readings()["ghosts_passed_size"] == pytest.approx(7**0.5 / 5, abs=1e-5)


def _teach(judge, pairs, steps=400):
    optimizer = torch.optim.Adam(judge.parameters(), 3e-3)
    none = torch.zeros(256, dtype=torch.bool)
    for _ in range(steps):
        state, truth = pairs(256)
        judge.lesson(state, truth, _unit(torch.randn(256, DIM)), none).backward()
        optimizer.step()
        optimizer.zero_grad()
    state, truth = pairs(4096)
    judge.lesson(state, truth, truth, torch.ones(4096, dtype=torch.bool))
    out = judge.readings()
    return float(out["ghosts_seats_new"]), float(out["ghosts_state_new"])


def test_it_learns_which_answer_belongs_to_a_state():
    turn = torch.linalg.qr(torch.randn(DIM, DIM))[0]

    def pairs(count):
        state = _unit(torch.randn(count, DIM))
        return state, _unit(state @ turn + 0.5 * torch.randn(count, DIM))

    assert min(_teach(_judge(), pairs)) > 0.7


def test_it_cannot_learn_what_a_ghost_looks_like():
    """Corrections that share a direction and have nothing to do with their state: a
    judge that could tell a ghost by its looks would win here."""
    shared = torch.randn(DIM)

    def pairs(count):
        truth = _unit(shared + 0.5 * torch.randn(count, DIM))
        return _unit(torch.randn(count, DIM)), truth

    assert max(_teach(_judge(), pairs)) < 0.35


def test_what_all_corrections_share_wins_the_seats_and_not_the_state():
    """When states have a shared direction too, the judge can tell which way round a
    pair is turned. That is enough to beat a ghost and worth nothing against another."""
    states, truths = torch.randn(2, DIM)

    def pairs(count):
        noise = torch.randn(2, count, DIM)
        return _unit(states + 0.5 * noise[0]), _unit(truths + 0.5 * noise[1])

    seats, state = _teach(_judge(), pairs)
    assert seats > 0.8 and state < 0.35


def test_versions_that_are_equally_wrong_owe_each_other_nothing():
    judge = _judge()
    truth = torch.zeros(8, DIM)
    truth[:, 0] = DIM**0.5
    answer = torch.zeros(8, DIM)  # shares no seat with the truth, nor do its ghosts
    answer[:, 8] = DIM**0.5
    judge.score = lambda state, versions: torch.zeros(8, versions.shape[1])
    loss = judge.lesson(torch.randn(8, DIM), truth, answer, torch.zeros(8).bool())
    # Three ghosts at a full margin each, over seven offers; the copies of the truth
    # and the five wrong versions owe nothing. The edit is a full cosine away.
    assert float(loss.detach()) == pytest.approx(3 / 7 + 1.0, abs=1e-5)


def test_each_loss_reaches_what_it_should():
    judge = _judge()
    state, answer = torch.randn(1, 6, DIM), _unit(torch.randn(1, 6, DIM))
    answer.requires_grad_()
    judge(state, answer, False).square().sum().backward()
    assert answer.grad.abs().sum() > 0
    judge(state, answer, False)[..., 0].sum().backward()
    assert judge.edit.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in judge.tower.parameters())
    assert judge.ask.weight.grad is None
    answer.grad = None
    none = torch.zeros(6).bool()
    judge.lesson(state[0], torch.randn(6, DIM), answer[0].detach(), none).backward()
    assert all(p.grad.abs().sum() > 0 for p in judge.tower.parameters())


def test_a_new_set_is_graded_before_it_is_taught(trained):
    cache = trained.train().decoder.fast_weights.cache
    cache._taught_up_to = int(cache.admitted) - 1
    for expected in (True, False):
        cache.begin()
        cache.loss()
        assert ("ghosts_state_new" in cache.judge.readings()) == expected
        cache.release()


def test_the_lessons_stay_in_the_cache():
    model = _model().train()
    for _ in range(4):
        ids = torch.randint(1, 64, (2, 32))
        model(input_ids=ids, labels=ids[:, 1:].contiguous())
    cache = model.decoder.fast_weights.cache
    cache.begin()
    cache.loss().backward()
    touched = {n for n, p in model.named_parameters() if p.grad is not None}
    assert any("judge.tower" in name for name in touched)
    assert all("fast_weights.cache" in name for name in touched)


def test_the_model_stays_causal(trained):
    trained.eval()
    ids = torch.randint(1, 64, (2, 32))
    other = ids.clone()
    other[:, 24:] = torch.randint(1, 64, (2, 8))
    effort = trained.decoder.fast_weights.effort
    sell = effort.sell
    effort.sell = lambda state, loop, stop, ahead=None: sell(state, loop, False, ahead)
    outs = []
    with torch.no_grad():
        for tokens in (ids, other):
            torch.manual_seed(3)
            outs.append(trained(input_ids=tokens).logits[:, :24])
    del effort.sell
    trained.train()
    assert torch.allclose(*outs, atol=1e-4)


def test_the_probes_and_the_cards_cover_it(trained):
    ids = torch.randint(1, 64, (2, 32))
    costs = fast_weights_costs(trained.eval(), ids)
    judge = trained.train().decoder.fast_weights.cache.judge
    for flag in ("ghosted", "unjudged", "unedited"):
        key = f"val_fast_weights_{flag}"
        assert costs[key].isfinite() and key in TRAINING_METRIC_REGISTRY
        assert getattr(judge, flag) is False
    assert costs["val_fast_weights_ghosted"].abs() > 0
    trained(input_ids=ids, labels=ids[:, 1:].contiguous())
    keys = {k for k in trained.get_metrics() if "/ghosts_" in k}
    assert {f"fast_weights/{name}" for name in READINGS} <= keys
    patterns = [c.get("key_pattern") for c in COMPOSITE_METRIC_REGISTRY]
    for key in {
        *keys,
        "fast_weights/ghosts_seats_new",
        "fast_weights/ghosts_state_new",
    }:
        assert any(p and re.search(p, key) for p in patterns), key


def test_it_names_what_it_needs():
    with pytest.raises(ValueError, match="exchange"):
        SupportCache(DIM, vocab=64, sets=4, ghosts=True)
    with pytest.raises(ValueError, match="divisible by 4"):
        GhostJudge(DIM + 2)
    assert (PLAIN, EDITED, VERSIONS) == (0, 1, 5)
