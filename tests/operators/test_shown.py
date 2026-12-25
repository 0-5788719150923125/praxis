"""Tests for praxis/operators/shown.py: every operator's result on the last two
numbers, read at once by attention, with nothing picked."""

import pytest
import torch
import torch.nn.functional as F

from praxis import PraxisConfig, PraxisForCausalLM, registry
from praxis.metrics.operators_probe import operators_costs
from praxis.operators.shown import ShownOperators


def _config(**overrides):
    fields = dict(
        hidden_size=32,
        embed_size=32,
        num_heads=4,
        depth=8,
        num_layers=1,
        vocab_size=264,
        byte_offset=4,
        max_position_embeddings=1024,
        decoder_type="sequential",
        block_type="transformer",
        attention_type="self_attention",
        halting_type="equilibrium",
        operators="arithmetic_shown",
        device="cpu",
    )
    fields.update(overrides)
    return PraxisConfig(**fields)


def _ids(*texts):
    length = max(len(t) for t in texts)
    return torch.tensor([[ord(c) + 4 for c in t.ljust(length)] for t in texts])


def _module(seed=0):
    torch.manual_seed(seed)
    return registry.lookup("operators", "arithmetic_shown")(_config())


def _begin(module, text):
    module.begin(_ids(text), torch.arange(len(text)).view(1, -1))


def test_every_result_of_the_last_two_numbers_is_shown():
    module = _module()
    _begin(module, "7 * 6 = ")
    results = dict(zip(module.names, module._results[-1].tolist()))
    assert results["multiply"] == 42 and results["add"] == 13
    assert results["subtract"] == 1 and results["keep"] == 6 and results["drop"] == 7
    assert module._shown.shape[-2] == len(module.names)
    module.release()


def test_the_read_is_a_share_of_every_result_per_head():
    module = _module()
    _begin(module, "12 + 30 = ")
    state = torch.randn(len(module._numbers.stack), 32)
    places = module._numbers.index[:, 1]
    share = module._shares(state, places)
    assert share.shape == (len(state), module.heads, len(module.names))
    assert torch.allclose(share.sum(-1), torch.ones(len(state), module.heads))
    module.idling = True
    assert (module._shares(state, places).argmax(-1) == module.idle).all()
    module.idling, module.drawing = False, True
    drawn = module._shares(state, places)
    assert torch.equal(drawn, module._shares(state, places))  # drawn once, at init
    assert drawn.max(-1).values.eq(1).all()
    module.release()


def test_the_read_learns_which_result_the_text_calls_for():
    """With the right operator written in the state, the heads learn to lean on it
    by the ordinary gradient: nothing is picked."""
    module = _module()
    signs = {"+": "add", "-": "subtract", "*": "multiply"}
    texts = [f"{a} {s} {b} = " for a, b in ((12, 30), (9, 7), (44, 3)) for s in signs]
    marks = torch.randn(len(signs), 32)
    optimizer = torch.optim.Adam(module.parameters(), 3e-2)
    for _ in range(150):
        loss = 0.0
        for text in texts:
            _begin(module, text)
            want = module.names.index(signs[text.split()[1]])
            state = marks[list(signs).index(text.split()[1])].expand(
                len(module._numbers.stack), -1
            )
            share = module._shares(state, module._numbers.index[:, 1])
            loss = loss - share[-1, :, want].clamp_min(1e-9).log().mean()
            module.release()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    for text in texts:
        _begin(module, text)
        want = module.names.index(signs[text.split()[1]])
        state = marks[list(signs).index(text.split()[1])].expand(
            len(module._numbers.stack), -1
        )
        share = module._shares(state, module._numbers.index[:, 1])
        assert share[-1, :, want].mean() > 0.9, text
        module.release()


def _model(**overrides):
    torch.manual_seed(0)
    return PraxisForCausalLM(_config(**overrides))


def test_the_model_starts_as_the_model_without_it():
    shown, plain = _model().eval(), _model(operators="none").eval()
    missing, unexpected = plain.load_state_dict(shown.state_dict(), strict=False)
    assert not missing and all("operators" in k for k in unexpected)
    ids = _ids("12 + 30 = 42. 7 times 6 is 42.")
    with torch.no_grad():
        torch.manual_seed(1)
        a = shown(input_ids=ids).logits
        torch.manual_seed(1)
        b = plain(input_ids=ids).logits
    assert torch.allclose(a, b, atol=1e-6)


def test_no_logit_depends_on_later_text():
    model = _model().eval()
    with torch.no_grad():
        model.decoder.operators.tell.weight.normal_()
    a, b = "12 + 30 = 42 and 9 * 9 = 81 ok", "12 + 30 = 42 and 9 * 7 = 63 no"
    cut = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    with torch.no_grad():
        torch.manual_seed(1)
        one = model(input_ids=_ids(a)).logits
        torch.manual_seed(1)
        two = model(input_ids=_ids(b)).logits
    assert torch.allclose(one[:, : cut - 1], two[:, : cut - 1], atol=1e-4)
    assert not torch.allclose(one[:, cut:], two[:, cut:], atol=1e-4)


def test_a_trained_forward_reports_its_shares_and_trains_the_read():
    model = _model().train()
    with torch.no_grad():
        model.decoder.operators.tell.weight.normal_(0, 0.1)
    ids = _ids("12 + 30 = 42. 7 times 6 is 42.")
    outputs = model(input_ids=ids, labels=ids[:, 1:].contiguous())
    outputs.loss.backward()
    operators = model.decoder.operators
    for name in ("query", "key", "tell"):
        assert getattr(operators, name).weight.grad.abs().sum() > 0, name
    assert operators.operator.grad.abs().sum() > 0
    metrics = model.decoder.get_metrics()
    shares = [v for k, v in metrics.items() if k.startswith("operators/pick_")]
    assert len(shares) == 11 and abs(sum(shares) - 1) < 1e-5
    for key in ("read_size", "answer_right", "answer_reachable", "answer_copied"):
        assert f"operators/{key}" in metrics, key
    assert metrics["operators/answer_reachable"] > 0


def test_the_probe_reads_the_drawn_operator_too():
    model = _model().eval()
    with torch.no_grad():
        model.decoder.operators.tell.weight.normal_()
    torch.manual_seed(1)
    costs = operators_costs(model, _ids("12 + 30 = 42 ok", "7 and 8 make 15"))
    assert "val_operators_exam_drawn" in costs and "val_operators_exam_idle" in costs
    assert all(torch.isfinite(v) for v in costs.values())
    assert costs["val_operators_exam_drawn"] != 0
    operators = model.decoder.operators
    assert not (operators.off or operators.idling or operators.drawing)


def test_no_method_shadows_the_base_module():
    own = {name for name in vars(ShownOperators) if not name.startswith("__")}
    assert own & set(dir(torch.nn.Module)) <= {"forward", "extra_repr"}
    _module().to(torch.float64)


def test_the_compiler_never_sees_a_tensor_sized_by_the_text():
    for name in ("begin", "forward", "hindsight", "_summarize"):
        assert getattr(
            getattr(ShownOperators, name), "_torchdynamo_disable", False
        ), name
