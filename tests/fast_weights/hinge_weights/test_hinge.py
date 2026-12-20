"""Tests for praxis/fast_weights/hinge_weights/hinge.py: corrections written by the prefix's
support vectors, read by later positions, inside an equilibrium solve."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from praxis import PraxisConfig, PraxisForCausalLM, registry
from praxis.containers import LossContainer
from praxis.fast_weights.hinge_weights.hinge import HingeWeights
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
    module = HingeWeights(_config(), routing=routing, grade=grade)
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
    for key in (
        "support_share",
        "hit_rate",
        "hit_chance",
        "write_first",
        "write_exit",
        "writers_first",
        "writers_exit",
        "read_size",
        "scale",
        "writers_h0",
        "write_h3",
        "write_q1",
        "write_q4",
        "writers_l0",
    ):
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
    assert all(abs(t - 32**0.5) < 1e-4 for t in temps)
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
        if isinstance(module, HingeWeights):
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
    assert not any(
        m.off or m.unhashed for m in model.modules() if isinstance(m, HingeWeights)
    )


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
    module = HingeWeights(_config(), grade="tempered", witness=8).eval()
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
        if isinstance(module, HingeWeights):
            with torch.no_grad():
                module.witness.read.weight.normal_(0.0, 0.5)
    ids = torch.randint(0, 64, (2, 12))
    torch.manual_seed(1)
    costs = fast_weights_costs(model, ids)
    assert {"val_fast_weights_witness", "val_fast_weights_pooled"} <= set(costs)
    assert costs["val_fast_weights_witness"] != 0


# --- the enclave ---------------------------------------------------------------


def _enclave_module(seed=0, noise=0.3):
    """A module whose reads are open and whose grader was fitted on a world where
    the next input is a fixed linear map of the state, plus noise."""
    torch.manual_seed(seed)
    module = HingeWeights(_config(), grade="ranked", window=True, witness=8)
    with torch.no_grad():
        module.output.weight.normal_(0.0, 0.3)
        module.enclave.read.weight.normal_(0.0, 0.3)
        module.witness.read.weight.normal_(0.0, 0.3)
    module.world = torch.randn(32, 32)
    module.train()
    for _ in range(30):
        x, h = _world(module, 4, 24, noise)
        _read(module, x, h)
    return module.eval()


def _world(module, batch, length, noise=0.3):
    h = torch.randn(batch, length, 32)
    x = torch.randn(batch, length, 32)
    x[:, 1:] = h[:, :-1] @ module.world / 32**0.5 + noise * x[:, 1:]
    return x, h


def _grades(module, x, h):
    """The verdicts one read was weighed with."""
    caught = {}
    grade = module.enclave.grade

    def spy(*args):
        caught["grades"] = grade(*args)
        return caught["grades"]

    module.enclave.grade = spy
    try:
        with torch.no_grad():
            _read(module, x, h)
    finally:
        del module.enclave.grade
    return caught["grades"]


def test_the_enclave_profile_starts_as_the_model_without_it():
    fast, plain = _decoder(fast_weights="hinge_enclave"), _decoder(fast_weights="none")
    plain.load_state_dict(fast.state_dict(), strict=False)
    fast.train()
    fast(torch.randn(2, 6, 32), losses=LossContainer())  # a fitted grader too
    fast.eval(), plain.eval()
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        torch.manual_seed(1)
        a = fast(x, losses=LossContainer())[0]
        torch.manual_seed(1)
        b = plain(x, losses=LossContainer())[0]
    assert torch.allclose(a, b, atol=1e-6)


def test_the_enclave_learns_to_grade_from_statistics_alone():
    module = _enclave_module()
    x, h = _world(module, 4, 24)
    related = _grades(module, x, h)
    unrelated = _grades(module, torch.randn_like(x), h)
    assert related.verdict.mean() < 0.1 and related.hit.float().mean() > 0.6
    assert abs(unrelated.verdict.mean() - 0.5) < 0.15


def test_the_enclave_solves_the_ridge_regression():
    module = HingeWeights(_config(), grade="ranked")
    module.train()
    x, h = torch.randn(4, 40, 32), torch.randn(4, 40, 32) + 2.0
    _read(module, x, h)
    states = h[:, :-1].reshape(-1, 32)
    answers = nn.functional.normalize(x, dim=-1)[:, 1:].reshape(-1, 32)
    a, b = states - states.mean(0), answers - answers.mean(0)
    ridge = 0.01 * a.square().sum() / len(a) / 32
    expected = torch.linalg.solve(
        a.T @ a / len(a) + ridge * torch.eye(32), a.T @ b / len(a)
    )
    assert torch.allclose(module.enclave.weight[:, :-1], expected, atol=1e-4)


def test_no_gradient_reaches_the_enclave_and_none_leaves_it():
    decoder = _decoder(fast_weights="hinge_enclave").train()
    enclave = decoder.fast_weights.enclave
    assert [n for n, _ in enclave.named_parameters()] == ["read.weight"]
    module = _enclave_module()
    x, h = _world(module, 2, 12)
    h.requires_grad_()
    module.begin(x)
    seen = torch.ones(2, 11, 12, dtype=torch.bool).tril()
    grades = module.enclave.grade(
        h, nn.functional.normalize(x, dim=-1), seen, torch.ones(2, 11).bool(), False
    )
    module.release()
    assert not any(part.requires_grad for part in grades)


def test_the_statistics_move_only_in_a_trained_forward():
    decoder = _decoder(fast_weights="hinge_enclave")
    enclave = decoder.fast_weights.enclave
    decoder.eval()
    with torch.no_grad():
        decoder(torch.randn(2, 6, 32), losses=LossContainer())
    assert enclave.updates == 0 and enclave.weight.abs().sum() == 0
    decoder.train()
    decoder(torch.randn(2, 6, 32), losses=LossContainer())
    assert enclave.updates == 1 and enclave.weight.abs().sum() > 0


def test_an_update_that_is_not_finite_is_dropped():
    module = _enclave_module()
    before = {k: v.clone() for k, v in module.enclave.state_dict().items()}
    x, h = _world(module, 2, 12)
    h[0, 3] = float("nan")
    module.train()
    _read(module, x, h)
    assert module.enclave.get_metrics()["enclave_dropped"] == 1.0
    for key, value in module.enclave.state_dict().items():
        assert torch.equal(value, before[key]), key


def test_the_enclave_read_is_causal_and_stays_in_its_document():
    module = _enclave_module()
    x, h = _world(module, 1, 10)
    x2, h2 = x.clone(), h.clone()
    x2[:, 6:] += torch.randn(1, 4, 32)
    h2[:, 6:] += torch.randn(1, 4, 32)
    docs = torch.tensor([[1] * 6 + [2] * 4])
    with torch.no_grad():
        before, after = _read(module, x, h), _read(module, x2, h2)
        assert torch.allclose(before[:, :6], after[:, :6], atol=1e-5)
        assert not torch.allclose(before[:, 7:], after[:, 7:])
        x3, h3 = x.clone(), h.clone()
        x3[:, :6] += torch.randn(1, 6, 32)
        h3[:, :6] += torch.randn(1, 6, 32)
        before = _read(module, x, h, block_ids=docs)
        after = _read(module, x3, h3, block_ids=docs)
        assert torch.allclose(before[:, 6:], after[:, 6:], atol=1e-5)


def test_a_window_passes_the_newest_write_whole_and_fades_the_rest():
    module = HingeWeights(_config(), window=True)
    window = module._window(torch.arange(12))  # [H, t, s]
    assert torch.allclose(module.log_width.exp(), torch.tensor([1.0, 2.0, 4.0, 8.0]))
    assert torch.allclose(window[:, 9, 8], torch.ones(4))
    assert (window[:, 9, 1:9].diff(dim=-1) > 0).all()  # newer counts for more
    assert (window[:, 9, 5].diff() > 0).all()  # wider heads reach further back


def test_the_window_widths_train():
    decoder = _decoder(fast_weights="hinge_enclave").train()
    fast = decoder.fast_weights
    with torch.no_grad():
        fast.output.weight.normal_(0.0, 0.3)
    for _ in range(2):  # the first forward has no grader, so nothing is written
        out = decoder(torch.randn(2, 8, 32), losses=LossContainer())[0]
    out.pow(2).mean().backward()
    assert (fast.log_width.grad.abs() > 0).all()


def test_agreement_is_the_mean_cosine_between_different_corrections():
    from praxis.fast_weights.enclave import Enclave

    one = torch.eye(8)[:1]
    same = Enclave.agreement(torch.ones(1, 1, 1, 5), one.expand(1, 5, 8))
    apart = Enclave.agreement(torch.ones(1, 1, 1, 5), torch.eye(8)[None, :5])
    lone = Enclave.agreement(torch.eye(5)[None, None, :1], torch.randn(1, 5, 8))
    assert torch.allclose(same, torch.ones(1, 1, 1))
    assert torch.allclose(apart, torch.zeros(1, 1, 1), atol=1e-6)
    assert torch.equal(lone, torch.zeros(1, 1, 1))
    mass, errors = torch.rand(1, 1, 1, 5), torch.randn(1, 5, 8)
    unit, w = nn.functional.normalize(errors[0], dim=-1), mass[0, 0, 0]
    pairs = torch.outer(w, w) * (1 - torch.eye(5))
    expected = (pairs * (unit @ unit.T)).sum() / pairs.sum()
    got = Enclave.agreement(mass, errors)
    assert torch.allclose(got, expected.view(1, 1, 1), atol=1e-5)


def test_the_enclave_solve_reports_its_readings():
    decoder = _decoder(fast_weights="hinge_enclave").train()
    for _ in range(2):
        decoder(torch.randn(2, 8, 32), losses=LossContainer())
    metrics = decoder.get_metrics()
    for key in (
        "hit_rate",
        "hit_chance",
        "write_exit",
        "writers_exit",
        "window_h0",
        "window_h3",
        "agreement_h0",
        "forecast_correlation",
        "enclave_movement",
        "enclave_read_size",
        "enclave_dropped",
        "witness_usage",
    ):
        assert f"fast_weights/{key}" in metrics, key
    for key in ("scale", "temperature_h0", "writers_h0"):
        assert f"fast_weights/{key}" not in metrics, key


def test_the_probe_costs_every_part_of_the_enclave():
    torch.manual_seed(0)
    model = PraxisForCausalLM(
        _config(
            vocab_size=64,
            max_position_embeddings=64,
            device="cpu",
            fast_weights="hinge_enclave",
        )
    )
    ids = torch.randint(0, 64, (2, 12))
    model.train()
    for _ in range(3):
        model(input_ids=ids, labels=ids[:, 1:].contiguous())
    model.eval()
    fast = [m for m in model.modules() if isinstance(m, HingeWeights)]
    with torch.no_grad():
        for module in fast:
            module.output.weight.normal_(0.0, 0.5)
            module.enclave.read.weight.normal_(0.0, 0.5)
            module.witness.read.weight.normal_(0.0, 0.5)
    torch.manual_seed(1)
    costs = fast_weights_costs(model, ids)
    parts = ("swap", "witness", "ungraded", "unwindowed", "enclave", "straight")
    assert set(costs) == {f"val_fast_weights_{part}" for part in parts}
    assert all(torch.isfinite(v) and v != 0 for v in costs.values())
    assert not any(m.ungraded or m.unwindowed or m.enclave.shuffled for m in fast)


def test_the_enclave_signals_arrive_standardized():
    module = _enclave_module(noise=3.0)
    caught = {}
    module.enclave.read.register_forward_hook(
        lambda _, args, out: caught.update(signals=args[0])
    )
    x, h = _world(module, 8, 24, noise=3.0)
    with torch.no_grad():
        _read(module, x, h)
    signals = caught["signals"][:, 4:].flatten(0, 1)
    assert signals.shape[-1] == 2 + 4 and signals.abs().max() <= 3.0
    assert (signals.mean(0).abs() < 0.5).all()
    spread = signals.std(0)
    assert (spread[1:] > 0.3).all() and (spread < 1.5).all()
    assert 0 < spread[0] < spread[1]  # a forecast varies less than its verdict


def test_misses_bend_the_line_within_their_document():
    """A document whose next input follows a map the statistics never saw."""
    torch.manual_seed(0)
    module = HingeWeights(_config(), grade="ranked", bend=True)
    module.world = torch.randn(32, 32)
    module.train()
    for _ in range(30):
        _read(module, *_world(module, 4, 24))
    module.eval()
    module.world = module.world + 2.0 * torch.randn(32, 32)
    x, h = _world(module, 16, 96)
    bent = _grades(module, x, h)
    module.enclave.straight = True
    straight = _grades(module, x, h)
    module.enclave.straight = False
    assert torch.equal(bent.straight, straight.hit)
    assert bent.verdict[:, 48:].mean() < 0.8 * straight.verdict[:, 48:].mean()
    # Until a document has an answered miss, its line is the fitted one.
    assert torch.allclose(bent.correction[:, 0], straight.correction[:, 0], atol=1e-5)


def test_the_bend_is_causal_and_stays_in_its_document():
    torch.manual_seed(0)
    module = HingeWeights(_config(), grade="ranked", bend=True)
    module.world = torch.randn(32, 32)
    module.train()
    for _ in range(10):
        _read(module, *_world(module, 4, 24, noise=2.0))
    module.eval()
    with torch.no_grad():
        module.output.weight.normal_(0.0, 0.5)
        x, h = _world(module, 1, 12, noise=2.0)
        x2, h2 = x.clone(), h.clone()
        x2[:, 7:] += torch.randn(1, 5, 32)
        h2[:, 7:] += torch.randn(1, 5, 32)
        before, after = _read(module, x, h), _read(module, x2, h2)
        assert torch.allclose(before[:, :7], after[:, :7], atol=1e-5)
        docs = torch.tensor([[1] * 6 + [2] * 6])
        x3, h3 = x.clone(), h.clone()
        x3[:, :6] += torch.randn(1, 6, 32)
        h3[:, :6] += torch.randn(1, 6, 32)
        before = _read(module, x, h, block_ids=docs)
        after = _read(module, x3, h3, block_ids=docs)
        assert torch.allclose(before[:, 6:], after[:, 6:], atol=1e-5)


# --- the sharp read ----------------------------------------------------------------


def test_sharp_needs_the_enclave_that_whitens():
    with pytest.raises(ValueError, match="sharp needs the ranked grade"):
        HingeWeights(PraxisConfig(hidden_size=32, num_heads=4), sharp=True)


def test_a_sharp_reader_picks_what_fits_or_nothing():
    module = HingeWeights(
        PraxisConfig(hidden_size=32, num_heads=4), grade="ranked", sharp=True
    )
    assert torch.equal(module.key.weight, module.query.weight)
    affinity = torch.full((1, 4, 1, 3), -0.2)
    mass = torch.ones(1, 4, 1, 3)
    assert module._pick(affinity, mass).sum(-1).max() < 0.1  # nothing fits
    affinity[..., 1] = 1.0
    picked = module._pick(affinity, mass)
    assert (picked[..., 1] > 0.9).all()
    mass[..., 1] = 0.0  # what writes nothing cannot be picked
    assert module._pick(affinity, mass)[..., 1].max() == 0
    (module._pick(affinity.requires_grad_(), mass)).sum().backward()
    assert affinity.grad.isfinite().all() and module.bar.grad.isfinite().all()


def test_the_whitener_undoes_the_states_covariance():
    from praxis.fast_weights.enclave import Enclave, Lesson

    enclave = Enclave(8, heads=0)
    mix = torch.diag(torch.linspace(0.5, 2.0, 8)) + torch.full((8, 8), 0.2).triu(1)
    state = torch.randn(4, 500, 8) @ mix + 2.0
    answer = F.normalize(torch.randn(4, 500, 8), dim=-1)
    ones = torch.ones(4, 500)
    none = torch.zeros(0)
    enclave._update(Lesson(state, answer, answer, ones, ones, ones > 0), none, none)
    white = (state.flatten(0, 1) - enclave.mean_state) @ enclave.whitener.t()
    assert torch.allclose(white.t() @ white / len(white), torch.eye(8), atol=0.1)
    assert torch.allclose(enclave.whiten(state).norm(dim=-1), ones, atol=1e-4)
