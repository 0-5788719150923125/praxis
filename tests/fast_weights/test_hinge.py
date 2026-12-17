"""Tests for praxis/fast_weights/hinge.py: corrections written by the prefix's
support vectors, read by later positions, inside an equilibrium solve."""

import torch
from torch import nn

from praxis import PraxisConfig, PraxisForCausalLM, registry
from praxis.containers import LossContainer
from praxis.fast_weights.hinge import HingeFastWeights
from praxis.metrics.fast_weights_probe import fast_weights_costs


def _config(**overrides):
    fields = dict(
        hidden_size=32,
        embed_size=32,
        num_heads=4,
        depth=8,
        num_layers=1,
        decoder_type="sequential",
        block_type="transformer",
        attention_type="self_attention",
        halting_type="equilibrium",
        fast_weights="hinge",
    )
    fields.update(overrides)
    return PraxisConfig(**fields)


def _decoder(**overrides):
    torch.manual_seed(0)
    return registry.lookup("decoders", "sequential")(_config(**overrides))


def _module(routing="all", seed=0, grade="hinge"):
    torch.manual_seed(seed)
    module = HingeFastWeights(_config(), routing=routing, grade=grade)
    with torch.no_grad():
        module.output.weight.normal_(0.0, 0.3)
    return module


def _read(module, x, h, valid=None, block_ids=None):
    module.begin(x, valid, block_ids)
    try:
        return module(h)
    finally:
        module.release()


def test_the_read_starts_at_zero():
    fast, plain = _decoder(), _decoder(fast_weights="none")
    missing, unexpected = plain.load_state_dict(fast.state_dict(), strict=False)
    assert not missing and unexpected
    assert all("fast_weights" in k for k in unexpected)
    fast.eval(), plain.eval()
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        torch.manual_seed(1)
        a = fast(x, losses=LossContainer())[0]
        torch.manual_seed(1)
        b = plain(x, losses=LossContainer())[0]
    assert torch.allclose(a, b, atol=1e-6)


def test_no_position_reads_its_own_future():
    module = _module().eval()
    x, h = torch.randn(1, 8, 32), torch.randn(1, 8, 32)
    with torch.no_grad():
        before = _read(module, x, h)
        x2, h2 = x.clone(), h.clone()
        x2[:, 5:] += torch.randn(1, 3, 32)
        h2[:, 5:] += torch.randn(1, 3, 32)
        after = _read(module, x2, h2)
    assert torch.allclose(before[:, :5], after[:, :5], atol=1e-6)
    assert not torch.allclose(before[:, 6:], after[:, 6:])


def test_a_position_predicted_with_margin_writes_nothing():
    module = _module().eval()
    x = torch.randn(1, 8, 32)
    # Each state predicts the next input up to a little noise, so every
    # correction is nonzero, and the true next input beats every seen one by a
    # cosine gap the scale makes far wider than the margin.
    h = torch.cat([x[:, 1:], torch.randn(1, 1, 32)], dim=1)
    h = h + 0.05 * torch.randn_like(h)
    with torch.no_grad():
        module.predict.weight.copy_(torch.eye(32))
        module.log_scale.fill_(10.0)
        confident = _read(module, x, h)
        module.log_scale.fill_(-10.0)
        unsure = _read(module, x, h)
    assert torch.allclose(confident, h, atol=1e-6)
    assert not torch.allclose(unsure, h)


def test_documents_do_not_read_each_other():
    module = _module().eval()
    x, h = torch.randn(1, 8, 32), torch.randn(1, 8, 32)
    docs = torch.tensor([[1, 1, 1, 1, 2, 2, 2, 2]])
    with torch.no_grad():
        before = _read(module, x, h, block_ids=docs)
        x2, h2 = x.clone(), h.clone()
        x2[:, :4] += torch.randn(1, 4, 32)
        h2[:, :4] += torch.randn(1, 4, 32)
        after = _read(module, x2, h2, block_ids=docs)
    assert torch.allclose(before[:, 4:], after[:, 4:], atol=1e-6)


def test_padding_neither_writes_nor_is_graded():
    module = _module().eval()
    x, h = torch.randn(1, 8, 32), torch.randn(1, 8, 32)
    valid = torch.tensor([[True] * 5 + [False] * 3])
    with torch.no_grad():
        before = _read(module, x, h, valid=valid)
        x2 = x.clone()
        x2[:, 5:] += torch.randn(1, 3, 32)
        after = _read(module, x2, h, valid=valid)
    assert torch.allclose(before[:, :5], after[:, :5], atol=1e-6)


def test_hashed_routing_splits_writes_and_the_probe_can_undo_it():
    module = _module(routing="hashed").eval()
    x, h = torch.randn(1, 8, 32), torch.randn(1, 8, 32)
    with torch.no_grad():
        hashed = _read(module, x, h)
        module.unhashed = True
        shared = _read(module, x, h)
        module.unhashed = False
    assert not torch.allclose(hashed, shared)
    plain = _module(routing="all").eval()
    with torch.no_grad():
        a = _read(plain, x, h)
        plain.unhashed = True
        b = _read(plain, x, h)
    assert torch.allclose(a, b)


def test_the_trained_solve_reports_its_readings():
    decoder = _decoder().train()
    decoder(torch.randn(2, 6, 32), losses=LossContainer())
    metrics = decoder.get_metrics()
    for key in ("support_share", "hit_rate", "hit_chance", "write_first",
                "write_exit", "writers_first", "writers_exit", "read_size",
                "scale", "writers_h0", "write_h3", "write_q1", "write_q4",
                "writers_l0"):
        assert f"fast_weights/{key}" in metrics, key
    assert "fast_weights/head_load" not in metrics
    assert "fast_weights/temperature_h0" not in metrics
    assert 0.0 <= metrics["fast_weights/hit_chance"] <= 1.0
    loops = [k for k in metrics if k.startswith("fast_weights/writers_l")]
    assert len(loops) == metrics["halting/train_loops"]
    assert all(0.0 <= metrics[k] <= 1.0 + 1e-6 for k in loops)


def test_the_tempered_solve_reports_a_temperature_per_head():
    decoder = _decoder(fast_weights="hinge_tempered").train()
    decoder(torch.randn(2, 6, 32), losses=LossContainer())
    metrics = decoder.get_metrics()
    temps = [metrics[f"fast_weights/temperature_h{h}"] for h in range(4)]
    assert all(abs(t - 32 ** 0.5) < 1e-4 for t in temps)
    assert "fast_weights/support_share" not in metrics
    assert "fast_weights/scale" not in metrics


def test_a_hot_head_writes_only_its_misses_and_a_cool_one_writes_everything():
    module = _module(grade="tempered").eval()
    x = torch.randn(1, 8, 32)
    h = torch.cat([x[:, 1:], torch.randn(1, 1, 32)], dim=1)
    h = h + 0.05 * torch.randn_like(h)
    with torch.no_grad():
        module.predict.weight.copy_(torch.eye(32))
        module.log_scale.fill_(10.0)  # every head hot: every position is a hit
        hot = _read(module, x, h)
        module.log_scale.fill_(-10.0)  # every head cool: everyone writes
        cool = _read(module, x, h)
    assert torch.allclose(hot, h, atol=1e-5)
    assert not torch.allclose(cool, h)


def test_the_tempered_write_weight_carries_a_gradient_to_each_temperature():
    decoder = _decoder(fast_weights="hinge_tempered").train()
    fast = decoder.fast_weights
    with torch.no_grad():
        fast.output.weight.normal_(0.0, 0.3)
        fast.log_scale.copy_(torch.tensor([0.0, 1.0, 2.0, 3.0]))
    out = decoder(torch.randn(2, 6, 32), losses=LossContainer())[0]
    out.pow(2).mean().backward()
    assert (fast.log_scale.grad.abs() > 0).all()


def test_pooling_the_temperatures_changes_a_read_whose_heads_differ():
    module = _module(grade="tempered").eval()
    x, h = torch.randn(1, 8, 32), torch.randn(1, 8, 32)
    with torch.no_grad():
        module.log_scale.copy_(torch.tensor([-2.0, 0.0, 2.0, 4.0]))
        apart = _read(module, x, h)
        module.pooled = True
        pooled = _read(module, x, h)
        module.pooled = False
        module.log_scale.fill_(1.0)
        same = _read(module, x, h)
        module.pooled = True
        same_pooled = _read(module, x, h)
    assert not torch.allclose(apart, pooled)
    assert torch.allclose(same, same_pooled, atol=1e-6)


def test_the_tempered_read_is_causal_too():
    module = _module(grade="tempered").eval()
    x, h = torch.randn(1, 8, 32), torch.randn(1, 8, 32)
    with torch.no_grad():
        before = _read(module, x, h)
        x2, h2 = x.clone(), h.clone()
        x2[:, 5:] += torch.randn(1, 3, 32)
        h2[:, 5:] += torch.randn(1, 3, 32)
        after = _read(module, x2, h2)
    assert torch.allclose(before[:, :5], after[:, :5], atol=1e-6)


def test_the_hinge_trains_only_through_the_read():
    decoder = _decoder().train()
    fast = decoder.fast_weights
    with torch.no_grad():
        fast.output.weight.normal_(0.0, 0.3)
    out = decoder(torch.randn(2, 6, 32), losses=LossContainer())[0]
    out.pow(2).mean().backward()
    for name in ("predict", "query", "key", "output"):
        grad = getattr(fast, name).weight.grad
        assert grad is not None and grad.abs().sum() > 0, name
    assert fast.log_scale.grad is not None


def test_the_probe_reports_bits_lost():
    torch.manual_seed(0)
    config = _config(
        vocab_size=64,
        max_position_embeddings=64,
        device="cpu",
        fast_weights="hinge_hashed",
    )
    model = PraxisForCausalLM(config).eval()
    for module in model.modules():
        if isinstance(module, HingeFastWeights):
            with torch.no_grad():
                module.output.weight.normal_(0.0, 0.3)
    ids = torch.randint(0, 64, (2, 12))
    torch.manual_seed(1)
    costs = fast_weights_costs(model, ids)
    assert set(costs) == {"val_fast_weights_swap", "val_fast_weights_unhashed"}
    assert all(torch.isfinite(v) for v in costs.values())
    torch.manual_seed(0)
    model = PraxisForCausalLM(
        _config(
            vocab_size=64,
            max_position_embeddings=64,
            device="cpu",
            fast_weights="hinge_tempered",
        )
    ).eval()
    torch.manual_seed(1)
    costs = fast_weights_costs(model, ids)
    assert set(costs) == {"val_fast_weights_swap", "val_fast_weights_pooled"}
    assert all(torch.isfinite(v) for v in costs.values())
    assert not any(m.off or m.unhashed for m in model.modules()
                   if isinstance(m, HingeFastWeights))


def test_a_decoder_that_cannot_hand_over_its_input_refuses():
    import pytest

    with pytest.raises(ValueError, match="sequential decoder"):
        registry.lookup("decoders", "parallel_mean")(
            _config(decoder_type="parallel_mean", halting_type=None)
        )


# --- the witness ---------------------------------------------------------------


def test_the_witness_starts_silent_and_takes_no_gradient():
    fast, plain = _decoder(fast_weights="hinge_witnessed"), _decoder(
        fast_weights="hinge_tempered"
    )
    missing, unexpected = plain.load_state_dict(fast.state_dict(), strict=False)
    assert not missing and all("witness" in k for k in unexpected)
    fast.eval(), plain.eval()
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        torch.manual_seed(1)
        a = fast(x, losses=LossContainer())[0]
        torch.manual_seed(1)
        b = plain(x, losses=LossContainer())[0]
    assert torch.allclose(a, b, atol=1e-6)
    witness = fast.fast_weights.witness
    assert [n for n, _ in witness.named_parameters()] == ["read.weight"]


def test_the_constellation_moves_only_in_a_trained_forward():
    decoder = _decoder(fast_weights="hinge_witnessed")
    witness = decoder.fast_weights.witness
    before = witness.centers.clone()
    decoder.eval()
    with torch.no_grad():
        decoder(torch.randn(2, 6, 32), losses=LossContainer())
    assert torch.equal(witness.centers, before)
    decoder.train()
    decoder(torch.randn(2, 6, 32), losses=LossContainer())
    assert not torch.equal(witness.centers, before)
    # Every point is now a mean of testimony or a restart on it: testimony
    # lives in [0, 1] (write weights) and [-2, 2] (cosine gap).
    assert witness.centers[:, :4].min() >= -1e-6
    assert witness.centers[:, :4].max() <= 1 + 1e-6


def test_the_witness_read_is_causal():
    module = HingeFastWeights(_config(), grade="tempered", witness=8).eval()
    torch.manual_seed(0)
    with torch.no_grad():
        module.witness.read.weight.normal_(0.0, 0.5)
    x, h = torch.randn(1, 8, 32), torch.randn(1, 8, 32)
    with torch.no_grad():
        before = _read(module, x, h)
        x2, h2 = x.clone(), h.clone()
        x2[:, 5:] += torch.randn(1, 3, 32)
        h2[:, 5:] += torch.randn(1, 3, 32)
        after = _read(module, x2, h2)
    assert torch.allclose(before[:, :5], after[:, :5], atol=1e-6)
    assert not torch.allclose(before[:, 6:], after[:, 6:])


def test_the_witnessed_solve_reports_the_constellation_and_its_drift():
    decoder = _decoder(fast_weights="hinge_witnessed").train()
    decoder(torch.randn(2, 6, 32), losses=LossContainer())
    metrics = decoder.get_metrics()
    for key in ("usage", "spread", "movement", "restarts", "drift_exit", "read_size"):
        assert f"fast_weights/witness_{key}" in metrics, key
    drift = [k for k in metrics if k.startswith("fast_weights/witness_drift_l")]
    assert len(drift) == metrics["halting/train_loops"] - 1
    assert 0.0 < metrics["fast_weights/witness_usage"] <= 1.0


def test_the_probe_reads_another_rows_record():
    torch.manual_seed(0)
    model = PraxisForCausalLM(
        _config(
            vocab_size=64,
            max_position_embeddings=64,
            device="cpu",
            fast_weights="hinge_witnessed",
        )
    ).eval()
    for module in model.modules():
        if isinstance(module, HingeFastWeights):
            with torch.no_grad():
                module.witness.read.weight.normal_(0.0, 0.5)
    ids = torch.randint(0, 64, (2, 12))
    torch.manual_seed(1)
    costs = fast_weights_costs(model, ids)
    assert {"val_fast_weights_witness", "val_fast_weights_pooled"} <= set(costs)
    assert costs["val_fast_weights_witness"] != 0
