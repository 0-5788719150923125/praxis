"""Tests for PEER's continuous weighting, its pick metrics and its place in a solve
(praxis/dense/peer.py, the "dense" registry entry "peer_continuous")."""

import pytest
import torch

from praxis import PraxisConfig, PraxisForCausalLM, registry
from praxis.dense.peer import ParameterEfficientExpertRetrieval
from praxis.metrics.peer_probe import retrieval_costs


def make_config(hidden_size=64, num_heads=4, **extra):
    config = PraxisConfig()
    config.hidden_size = hidden_size
    config.num_heads = num_heads
    config.activation = "gelu"
    config.dropout = 0.0
    for key, value in extra.items():
        setattr(config, key, value)
    return config


def _continuous(**extra):
    torch.manual_seed(0)
    return registry.lookup("dense", "peer_continuous")(make_config(**extra)).eval()


def test_the_registry_entry_is_continuous_and_named_in_the_repr():
    peer = _continuous()
    assert peer.continuous
    assert "weights=continuous" in repr(peer)
    assert not registry.lookup("dense", "peer")(make_config()).continuous


def test_the_bank_follows_the_expert_bank_flag():
    assert _continuous(expert_bank=1024).num_experts == 1024


def test_an_expert_at_the_edge_weighs_nothing_and_the_leader_keeps_its_sigmoid():
    peer = _continuous()
    scores = torch.tensor([3.0, 2.0, 1.5, 1.0, 0.9, 0.8, 0.7, 0.6, 0.6])
    weights = peer._weights(scores)
    assert weights.shape == (peer.k,)
    assert weights[-1] == pytest.approx(0.0)  # tied with the first left out
    assert weights[0] == pytest.approx(torch.sigmoid(torch.tensor(3.0)).item())
    assert (weights[:-1] > 0).all()


def test_the_output_moves_continuously_across_a_change_of_picks():
    """Walk the input along a line until some pick changes; the step in the output
    there is no larger than the steps beside it."""
    peer = _continuous()
    plain = registry.lookup("dense", "peer")(make_config()).eval()
    plain.load_state_dict(peer.state_dict())
    torch.manual_seed(1)
    start, direction = torch.randn(1, 1, 64), torch.randn(1, 1, 64)
    ts = torch.linspace(0, 1, 2001)
    path = start + ts.view(-1, 1, 1) * direction  # [T, 1, 64]

    def picks(x):
        sim = torch.einsum(
            "p b n h d, h k p d -> p b n h k", peer.queries(x), peer.keys
        )
        (sx, sy), (ix, iy) = sim.topk(peer.k, -1)
        grid = (sx.unsqueeze(-1) + sy.unsqueeze(-2)).flatten(-2)
        index = (ix.unsqueeze(-1) * peer.num_keys + iy.unsqueeze(-2)).flatten(-2)
        return index.gather(-1, grid.topk(peer.k, -1).indices).sort(-1).values

    with torch.no_grad():
        chosen = picks(path)
        flips = (chosen[1:] != chosen[:-1]).flatten(1).any(-1).nonzero().flatten()
        assert len(flips) > 0
        smooth = (peer(path)[1:] - peer(path)[:-1]).norm(dim=-1).flatten()
        hard = (plain(path)[1:] - plain(path)[:-1]).norm(dim=-1).flatten()
    typical_smooth, typical_hard = smooth.median(), hard.median()
    assert smooth[flips].max() < 20 * typical_smooth
    assert hard[flips].max() > 20 * typical_hard  # the sigmoid weighting jumps


def _model(**overrides):
    torch.manual_seed(0)
    fields = dict(
        vocab_size=64,
        hidden_size=32,
        embed_size=32,
        num_heads=4,
        depth=8,
        num_layers=1,
        decoder_type="sequential",
        block_type="transformer",
        attention_type="self_attention",
        halting_type="equilibrium",
        expert="peer_continuous",
        expert_bank=256,
    )
    fields.update(overrides)
    return PraxisForCausalLM(PraxisConfig(**fields))


def _peers(model):
    return [
        m for m in model.modules() if isinstance(m, ParameterEfficientExpertRetrieval)
    ]


def test_a_solve_commits_query_statistics_once_per_forward_not_per_loop():
    model = _model().train()
    (peer,) = _peers(model)
    assert peer._told and peer.queries[0].told
    norm = peer.queries[0]
    starts = []
    begin = peer.begin_solve
    peer.begin_solve = lambda: (starts.append(1), begin())
    ids = torch.randint(0, 64, (2, 24))
    for _ in range(2):
        model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
    # Every start but the first commits the forward before it; no loop does.
    assert len(starts) >= 2
    assert int(norm.num_batches_tracked) == len(starts) - 1


def test_a_solve_reports_the_bank_used_and_the_picks_that_change():
    model = _model().train()
    (peer,) = _peers(model)
    ids = torch.randint(0, 64, (2, 24))
    model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
    metrics = peer.training_metrics()
    assert set(metrics) == {
        "peer_bank_used",
        "peer_changed",
        "peer_changed_last",
        "peer_changed_last_weight",
    }
    assert 0 < metrics["peer_bank_used"] <= 1
    assert all(0 <= v <= 1 for v in metrics.values())
    assert peer.training_metrics() == {}  # reset at every report


def test_the_permuted_probe_costs_bits_and_leaves_the_model_as_it_was():
    model = _model().eval()
    ids = torch.randint(0, 64, (2, 24))
    with torch.no_grad():
        before = model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss
    costs = retrieval_costs(model, ids, aligned=False)
    assert set(costs) == {"val_peer_permuted"}
    assert torch.isfinite(costs["val_peer_permuted"])
    assert not any(p.permuted for p in _peers(model))
    with torch.no_grad():
        after = model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss
    assert after == pytest.approx(float(before))


def test_the_permutation_is_fixed_so_every_loop_reads_the_same_experts():
    peer = _continuous()
    picks = torch.arange(40).view(1, 1, 4, 10) % peer.num_experts
    assert torch.equal(peer._permute(picks), peer._permute(picks))
    assert not torch.equal(peer._permute(picks), picks)


def test_held_picks_are_made_at_the_first_loop_and_after_powers_of_two():
    peer = registry.lookup("dense", "peer_held")(make_config()).eval()
    assert peer.held and peer.continuous and "picks=held" in repr(peer)
    peer.solved_by_decoder()
    peer.begin_solve()
    picked = []
    retrieve = peer._retrieve
    peer._retrieve = lambda sim: (picked.append(peer._loop), retrieve(sim))[1]
    torch.manual_seed(0)
    x = torch.randn(1, 6, 64)
    with torch.no_grad():
        for loop in range(18):
            peer(x + 0.3 * loop * torch.randn_like(x))
    assert picked == [0, 1, 2, 4, 8, 16]
    peer.begin_solve()
    with torch.no_grad():
        peer(x)
    assert picked[-1] == 0  # a new forward picks anew


def test_held_experts_are_scored_by_each_loops_query():
    peer = registry.lookup("dense", "peer_held")(make_config()).eval()
    peer.solved_by_decoder()
    peer.begin_solve()
    torch.manual_seed(0)
    x = torch.randn(1, 6, 64)
    with torch.no_grad():
        for _ in range(3):
            peer(x)  # loops 0, 1, 2 pick
        held = peer._holding.clone()
        same = peer(x)  # loop 3 holds: the same input gives the same output
        moved = peer(x + 0.05 * torch.randn_like(x))  # loop 4 picks again
        peer.begin_solve()
        for _ in range(3):
            peer(x)
        again = peer(x)
    assert torch.allclose(same, again, atol=1e-6)
    assert not torch.allclose(same, moved)


def test_a_held_solve_runs_and_reports():
    model = _model(expert="peer_held").train()
    (peer,) = _peers(model)
    assert peer.held and peer._told
    ids = torch.randint(0, 64, (2, 24))
    model(input_ids=ids, labels=ids[:, 1:].contiguous()).loss.backward()
    assert "peer_bank_used" in peer.training_metrics()
    assert peer.keys.grad is not None and peer.keys.grad.abs().sum() > 0


def test_held_glu_experts_hold_their_picks_and_gate_them():
    peer = registry.lookup("dense", "peer_held_glu")(make_config()).eval()
    assert peer.held and peer.glu and peer.gate is not None
    assert "expert=glu" in repr(peer) and "picks=held" in repr(peer)
    peer.solved_by_decoder()
    peer.begin_solve()
    torch.manual_seed(0)
    x = torch.randn(1, 6, 64)
    with torch.no_grad():
        for _ in range(3):
            peer(x)
        same = peer(x)
        peer.begin_solve()
        for _ in range(3):
            peer(x)
        again = peer(x)
    assert torch.allclose(same, again, atol=1e-6)
    peer.train()
    peer(x).sum().backward()
    assert peer.gate.weight.grad is not None and peer.gate.weight.grad.abs().sum() > 0
