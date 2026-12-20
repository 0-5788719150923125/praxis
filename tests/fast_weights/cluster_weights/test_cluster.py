"""Tests for praxis/fast_weights/cluster_weights: groups of similar positions."""

import copy
import math
from functools import partial

import pytest
import torch
import torch.nn.functional as F

from praxis import PraxisConfig, PraxisForCausalLM, registry
from praxis.fast_weights import Together
from praxis.fast_weights.cluster_weights import ClusterWeights, cluster
from praxis.fast_weights.cluster_weights.groups import Groups, Members, Recent
from praxis.fast_weights.cluster_weights.smeans import nearest, smeans
from praxis.fast_weights.enclave import Enclave
from praxis.metrics.fast_weights_probe import fast_weights_costs

DIM, COUNT = 16, 8


def blobs(rows=4000, count=COUNT, dim=DIM, noise=0.1, seed=0):
    draw = torch.Generator().manual_seed(seed)
    middles = F.normalize(torch.randn(count, dim, generator=draw), dim=-1) * 3
    label = torch.randint(count, (rows,), generator=draw)
    return (
        middles,
        label,
        middles[label] + noise * torch.randn(rows, dim, generator=draw),
    )


@pytest.fixture
def small():
    """The kind with few groups, alone and beside the hinge."""
    kinds = registry.namespace("fast_weights")
    few = partial(ClusterWeights, groups=COUNT)
    registry.register("fast_weights", "few", few)
    registry.register(
        "fast_weights", "both", partial(Together, kinds=("hinge_enclave", "few"))
    )
    yield
    del kinds["few"], kinds["both"]


def build(profile, **overrides):
    torch.manual_seed(0)
    keys = dict(
        vocab_size=64,
        hidden_size=32,
        embed_size=32,
        num_heads=4,
        depth=4,
        num_layers=1,
        decoder_type="sequential",
        block_type="transformer",
        attention_type="self_attention",
        halting_type="equilibrium",
        fast_weights=profile,
    )
    return PraxisForCausalLM(PraxisConfig(**{**keys, **overrides})).train()


def train(model, steps, seed=0):
    draw = torch.Generator().manual_seed(seed)
    text = torch.randint(1, 64, (64,), generator=draw)
    optimizer = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(steps):
        starts = torch.randint(0, 64, (4, 1), generator=draw)
        ids = text[(starts + torch.arange(24)) % 64]
        model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    return ids


# --- s-means -----------------------------------------------------------------------


def test_smeans_finds_every_cluster():
    middles, _, x = blobs()
    centers = smeans(x, COUNT)
    assert nearest(middles, centers)[1].max() < 0.05
    assert nearest(middles, centers)[0].unique().numel() == COUNT


def test_smeans_beats_one_pass_of_random_centers():
    x = torch.randn(6000, DIM, generator=torch.Generator().manual_seed(1))
    made = nearest(x, smeans(x, 64))[1].mean()
    assert made < 0.8 * nearest(x, x[:64])[1].mean()


def test_smeans_needs_as_many_points_as_centers():
    with pytest.raises(ValueError, match="cannot make"):
        smeans(torch.randn(3, DIM), 4)
    assert smeans(torch.randn(4, DIM), 4).shape == (4, DIM)


def test_nearest_is_the_euclidean_one():
    x, centers = torch.randn(50, DIM), torch.randn(7, DIM)
    label, distance = nearest(x, centers, rows=13)
    least, want = torch.cdist(x, centers).min(-1)
    assert torch.equal(label, want)
    assert torch.allclose(distance, least.square(), atol=1e-4)


# --- groups ------------------------------------------------------------------------


class Plain:
    """An enclave that whitens nothing."""

    updates = torch.ones(1)

    def whiten(self, state):
        return F.normalize(state.float(), dim=-1)


def members(rows=4000, seed=0):
    """Each cluster of states has a correction and a surprise of its own."""
    _, label, state = blobs(rows, seed=seed)
    draw = torch.Generator().manual_seed(9)
    correction = torch.randn(COUNT, DIM, generator=draw)[label]
    surprise = torch.linspace(-1, 1, COUNT)[label]
    return Members(Plain().whiten(state), state, correction, surprise)


def filled():
    groups, known = Groups(DIM, COUNT), members()
    groups.join(known, smeans(known.place, COUNT), fade=0.0)
    return groups


def test_groups_recall_what_was_learned_near_the_reader():
    groups = filled()
    assert groups.formed and groups.size.sum() == 4000
    new = members(500, seed=0)
    told = groups.recall(new.place, groups.places(Plain()))
    assert torch.allclose(told.correction, new.correction, rtol=0.1, atol=0.1)
    assert torch.allclose(told.surprise, new.surprise, rtol=0.1, atol=0.1)
    wrong = groups.recall(new.place, groups.places(Plain()), shift=1)
    assert (wrong.correction - new.correction).square().mean() > 0.5


def test_a_group_of_few_says_little():
    groups = Groups(DIM, COUNT)
    one = Members(*(x[:1] for x in members()))
    groups.join(one, one.place.expand(COUNT, -1), fade=0.0)
    said = groups.says()[0][groups.size > 0]
    assert torch.allclose(said, one.correction / 5.0)  # 1 / (1 + 4)


def test_joining_moves_a_group_and_fades_the_rest():
    groups = filled()
    before = groups.size.clone(), groups.correction.clone()
    known = members()
    centers = groups.places(Plain())
    home = nearest(known.place, centers)[0]
    mine = Members(*(x[home == home[0]] for x in known))
    groups.join(mine._replace(correction=mine.correction + 1.0), centers)
    others = torch.arange(COUNT) != home[0]
    assert torch.allclose(groups.size[others], 0.99 * before[0][others])
    assert torch.allclose(groups.correction[others], before[1][others])
    assert (groups.correction[home[0]] - before[1][home[0]]).mean() > 0.4


def test_recent_keeps_the_last_positions_and_is_not_copied():
    recent = Recent(DIM, 100)
    known = members(250)
    for start in range(0, 250, 70):
        recent.add(Members(*(x[start : start + 70] for x in known)))
    assert recent.held == 100
    held = recent.take(Plain())
    assert set(held.surprise.tolist()) <= set(known.surprise.tolist())
    want = known.state[150:].sum(-1).sort().values
    assert torch.allclose(held.state.sum(-1).sort().values, want, atol=1e-4)
    assert recent.take(Plain(), 10).state.shape == (10, DIM)
    assert copy.deepcopy(recent).held == 0


# --- the module --------------------------------------------------------------------


def test_the_profiles_are_offered():
    every = registry.namespace("fast_weights")
    assert registry.unwrap(every["cluster_smeans"])[0] is ClusterWeights
    made = every["hinge_clustered"]
    assert made.func is Together
    assert made.keywords["kinds"] == ("hinge_sharpened", "cluster_smeans")


def test_an_untrained_model_is_the_model_without_it(small):
    with_groups, without = build("few").eval(), build("none").eval()
    without.load_state_dict(with_groups.state_dict(), strict=False)
    ids = torch.randint(1, 64, (2, 16))
    assert torch.allclose(with_groups(ids).logits, without(ids).logits)


@pytest.fixture
def trained(small):
    model = build("few")
    return model, train(model, 24)


def test_it_forms_groups_refits_them_and_reports(trained):
    model, ids = trained
    kind = model.decoder.fast_weights
    assert kind.groups.formed and kind.own is not None
    metrics = model.decoder.get_metrics()
    for name in (
        "groups",
        "average",
        "stored",
        "recent",
        "network",
        "document",
        "enclave",
    ):
        assert math.isfinite(metrics[f"cluster_weights/explained_{name}"])
    for name in ("explained_after_refit", "refits_kept", "in_use", "read_size"):
        assert f"cluster_weights/{name}" in metrics
    assert metrics["cluster_weights/read_size"] > 0
    assert "fast_weights/enclave_movement" in metrics
    # Nothing of the forward is kept.
    assert kind._centers is kind._members is kind._guess is None
    assert kind.own.lesson is None
    costs = fast_weights_costs(model.eval(), ids)
    assert set(costs) == {"val_fast_weights_swap", "val_fast_weights_clusters_shuffled"}
    assert all(cost != 0 for cost in costs.values())


def test_it_reads_the_past_alone(trained):
    model, _ = trained
    model.eval()
    ids = torch.randint(1, 64, (1, 16))
    other = ids.clone()
    other[:, 10:] = torch.randint(1, 64, (1, 6))
    # The solve stops for all positions together, so its length is held.
    model.decoder.halting.check = lambda *_: False
    a, b = model(ids).logits, model(other).logits
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-4)


def test_the_network_learns_from_its_own_loss_alone(trained):
    model, ids = trained
    model.train()
    model.zero_grad()
    kind = model.decoder.fast_weights
    kind.output.weight.data.zero_()
    kind.signal.weight.data.zero_()
    before = kind.groups.size.clone()
    model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
    with_network = {
        n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
    }
    assert with_network["decoder.fast_weights.network.0.weight"].abs().sum() > 0
    assert not torch.equal(before, kind.groups.size)
    assert all(not b.requires_grad for b in kind.groups.buffers())
    model.load_state_dict(model.state_dict())


def test_evaluation_learns_nothing(trained):
    model, ids = trained
    kind = model.eval().decoder.fast_weights
    before = [b.clone() for b in kind.groups.buffers()]
    held = kind._recent.held
    model(ids)
    assert all(torch.equal(a, b) for a, b in zip(before, kind.groups.buffers()))
    assert kind._recent.held == held


def test_a_refit_stays_only_if_it_predicts_better():
    kind = ClusterWeights(PraxisConfig(hidden_size=DIM), groups=COUNT)
    kind._lent = [Plain()]
    kind.fit[0] = 1.0  # a scale of 1
    for better in (True, False):
        kind.groups.become(filled())
        kind.challenger.become(filled())
        loser = kind.groups if better else kind.challenger
        loser.correction.neg_()
        kind._trying, kind._trial = True, []
        for step in range(cluster.TRIAL):
            kind._centers = kind.groups.places(Plain())
            kind._try(members(64, seed=0))
        assert not kind._trying
        told = kind.groups.recall(members(64).place, kind.groups.places(Plain()))
        assert (told.correction * members(64).correction).sum() > 0
        r = kind._readings
        assert (r["explained_after_refit"] > r["explained_before_refit"]) is better


def test_beside_the_hinge_it_shares_the_enclave(small):
    model = build("both")
    ids = train(model, 16)
    both = model.decoder.fast_weights
    hinge, few = both.kinds.values()
    assert few.enclave is hinge.enclave and few.own is None
    enclaves = [m for m in model.modules() if isinstance(m, Enclave)]
    assert len(enclaves) == 1 and few.groups.formed
    names = [n for n in model.state_dict() if "challenger" in n]
    assert not names  # a trial is not saved
    metrics = model.decoder.get_metrics()
    assert "fast_weights/read_size" in metrics
    assert "cluster_weights/explained_groups" in metrics
    costs = fast_weights_costs(model.eval(), ids)
    assert {"val_fast_weights_swap", "val_fast_weights_clusters"} <= set(costs)
    assert "val_fast_weights_ungraded" in costs


def test_together_shows_the_cache_and_the_market_once():
    model = build("hinge_clustered", depth=8)
    both = model.decoder.fast_weights
    hinge = both.kinds["hinge_sharpened"]
    assert both.cache is hinge.cache and both.effort is hinge.effort
    assert both.effort is not None
    assert not [n for n in model.state_dict() if n.startswith("decoder.fast_weights.c")]
    ids = torch.randint(1, 64, (2, 24))
    model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
