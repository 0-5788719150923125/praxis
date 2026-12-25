"""Tests for praxis/operators: exact chains on the numbers each position has read,
chosen by the model and trained only through the choice."""

import math
import random
from types import SimpleNamespace

import pytest
import torch

from praxis import PraxisConfig, PraxisForCausalLM, registry
from praxis.metrics.operators_probe import exam, operators_costs
from praxis.operators import check_tokenizer
from praxis.operators.loop import OperatorLoop
from praxis.operators.numbers import read_numbers
from praxis.operators.table import LIMIT, OPERATORS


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
        operators="arithmetic",
        device="cpu",
    )
    fields.update(overrides)
    return PraxisConfig(**fields)


def _ids(*texts):
    length = max(len(t) for t in texts)
    return torch.tensor([[ord(c) + 4 for c in t.ljust(length)] for t in texts])


def _parse(text, count=5, blocks=None, targets=False):
    ids = _ids(text)
    ends = torch.arange(len(text)).view(1, -1)
    return read_numbers(ids, ends, blocks, 4, count, targets)


def _at(text, **kw):
    """The stack and the unfinished digits at the end of ``text``."""
    n = _parse(text, **kw)
    if n is None or n.index[-1, 1] != len(text) - 1:
        return None, ""
    values = n.values[n.stack[-1]][: n.depth[n.stack[-1]]].tolist()
    return values, "".join(str(d) for d in n.written[-1].tolist() if d >= 0)


def _module(seed=0):
    torch.manual_seed(seed)
    module = registry.lookup("operators", "arithmetic")(_config())
    with torch.no_grad():
        module.tell.weight.normal_()
    return module


def _run(module, text, picks):
    """The number a chain ends in at the end of ``text``, and what it returns."""
    module.begin(_ids(text), torch.tensor([[len(text) - 1]]))
    chain = torch.tensor([[module.names.index(name) for name in picks]])
    top, used = module._look_up(module._node(chain))
    features = module._features(top, used, module._numbers.written)[0]
    module.release()
    return top.item(), features


def _spelled(features):
    places = features[:-4].view(-1, 11)
    return "".join(str(int(p.argmax()) - 1) for p in places if p.argmax() > 0)


# --- reading -------------------------------------------------------------------


def test_a_number_counts_once_the_byte_after_it_is_read():
    assert _at("12 + 7") == ([12], "7")
    assert _at("12 + 7 ") == ([7, 12], "")
    assert _at("add 91,385 and 81,731 ") == ([81731, 91385], "")
    assert _at("3, 4, 5.") == ([5, 4, 3], "")
    assert _at("91,3") == (None, "")  # nothing finished yet
    assert _at("5 and 91,3") == ([5], "913")
    assert _at("none here") == (None, "")


def test_every_reading_comes_from_the_prefix_alone():
    draw = random.Random(0)
    for _ in range(40):
        text = "".join(draw.choice("0123456789,,  .x") for _ in range(40))
        cut = draw.randint(5, 35)
        other = text[:cut] + "".join(
            draw.choice("0123456789, ") for _ in range(40 - cut)
        )
        a, b = _parse(text), _parse(other)
        for n, m in ((a, b), (b, a)):
            if n is None:
                continue
            early = n.index[:, 1] < cut
            if m is None:
                assert not early.any()
                continue
            same = m.index[:, 1] < cut
            assert torch.equal(n.index[early], m.index[same])
            assert torch.equal(n.written[early], m.written[same])
            assert torch.equal(n.values[n.stack][early], m.values[m.stack][same])
            assert torch.equal(n.depth[n.stack][early], m.depth[m.stack][same])


def test_a_number_stays_in_its_document_and_a_long_one_is_skipped():
    blocks = torch.tensor([[1] * 5 + [2] * 5])
    assert _at("12 7 3 4 .", blocks=blocks)[0] == [4, 3]
    assert _at("8 " + "9" * 30 + " ")[0] == [8]


def test_a_target_is_the_number_the_next_position_spells():
    n = _parse("2 + 3 = 5.", targets=True)
    by_place = dict(zip(n.index[:, 1].tolist(), n.target.tolist()))
    assert by_place[7] == 5 and by_place[3] == 3 and by_place[5] == -1


# --- computing -----------------------------------------------------------------


def test_the_operators_agree_with_python():
    draw = random.Random(1)
    pairs = [
        (
            draw.randint(0, 10 ** draw.randint(1, 15) - 1),
            draw.randint(0, 10 ** draw.randint(1, 15) - 1),
        )
        for _ in range(300)
    ]
    pairs += [(draw.randint(-50, 50), draw.randint(0, 9)) for _ in range(100)]
    pairs += [(5, 0), (0, 0), (1, 10**14), (-1, 10**14 + 1), (0, 10**14)]
    head, tail = (torch.tensor(z) for z in zip(*pairs))
    truth = {
        "keep": lambda a, b: b,
        "drop": lambda a, b: a,
        "add": lambda a, b: a + b,
        "subtract": lambda a, b: a - b,
        "multiply": lambda a, b: a * b,
        "divide": lambda a, b: a // b if b else None,
        "remainder": lambda a, b: a % b if b else None,
        "power": lambda a, b: (
            a**b if b < 64 else (a ** (b % 2 + 2) if abs(a) < 2 else None)
        ),
        "root": lambda a, b: math.isqrt(b) if b >= 0 else None,
        "larger": max,
        "smaller": min,
    }
    assert set(truth) == set(OPERATORS)
    for name, operator in OPERATORS.items():
        value, defined = operator(head, tail)
        for (a, b), got, fine in zip(pairs, value.tolist(), defined.tolist()):
            want = truth[name](a, b)
            fine = fine and abs(got) < LIMIT
            if want is None or abs(want) >= LIMIT:
                assert not fine, (name, a, b, got)
            else:
                assert fine and got == want, (name, a, b, got, want)


def test_a_chain_folds_the_stack_from_the_latest_number_back():
    module = _module()
    assert _run(module, "7 + 3 + 2 = ", ["add", "add", "keep"])[0] == 12
    assert _run(module, "12 * 3 = ", ["multiply"])[0] == 36
    assert _run(module, "12 + 7 in 2024: ", ["drop", "add"])[0] == 19
    assert _run(module, "3 and 16 ", ["root", "multiply"])[0] == 12


def test_an_operator_that_cannot_apply_leaves_the_stack_alone():
    module = _module()
    assert _run(module, "5 ", ["add"])[0] == 5  # no second number
    assert _run(module, "7 3 ", ["add", "add", "multiply"])[0] == 10
    assert _run(module, "8 0 ", ["divide"])[0] == 0
    assert _run(module, "4 8 0 ", ["divide", "drop", "add"])[0] == 12
    long = "9" * 15
    assert _run(module, f"{long} {long} ", ["multiply", "subtract"])[0] == 0


def test_a_number_being_written_returns_only_its_missing_digits():
    module = _module()
    value, features = _run(module, "120 + 45 = ", ["add"])
    assert value == 165 and _spelled(features) == "165"
    assert _spelled(_run(module, "120 + 45 = 1", ["add"])[1]) == "65"
    assert _spelled(_run(module, "120 + 45 = 9", ["add"])[1]) == ""
    negative = _run(module, "3 - 10 ", ["subtract"])[1]
    assert _spelled(negative) == "7" and negative[-3] == 1


def test_every_swap_is_the_chain_with_one_pick_changed():
    module = _module()
    text = "9 4 7 2 "
    picks = ["add", "keep", "multiply"]
    module.begin(_ids(text), torch.tensor([[len(text) - 1]]))
    chosen = torch.tensor([[module.names.index(p) for p in picks]])
    top, _ = module._swaps(chosen)
    for step in range(3):
        for i, name in enumerate(module.names):
            chain = [*picks[:step], name, *picks[step + 1 :]]
            want = _run(module, text, chain)[0]
            got = top[0, step, i].item()
            assert got == want, (chain, got, want)


# --- learning ------------------------------------------------------------------


def test_the_value_is_the_chosen_chain_and_the_gradient_weighs_the_others():
    module = _module().train()
    text = "20 + 5 = "
    state = torch.randn(1, 1, 32)
    module.begin(_ids(text), torch.tensor([[len(text) - 1]]))
    with torch.no_grad():
        plain = module(state)
    traced = module(state)
    assert torch.allclose(plain, traced, atol=1e-6)
    picks = module._picks[-1]
    module.release()  # the decoder releases before the backward pass
    traced.sum().backward()
    for name in ("ask", "hear", "tell"):
        assert getattr(module, name).weight.grad.abs().sum() > 0, name
    # The same gradient, from the formula written out.
    got = module.ask.weight.grad.clone()
    module.zero_grad()
    module.begin(_ids(text), torch.tensor([[len(text) - 1]]))
    weights = []
    question = state[0] / state[0].square().mean().sqrt()
    for step in range(3):
        options = torch.nn.functional.normalize(module.ask.weight, dim=-1)
        weights.append(
            (2 * torch.nn.functional.normalize(question, dim=-1) @ options.t()).softmax(
                -1
            )
        )
        top, used = module._look_up(module._node(picks[:, : step + 1]))
        seen = module._features(top, used, module._numbers.written)
        question = question + module.hear(seen)
    w = torch.stack(weights, 1)
    features = module._features(*module._swaps(picks), module._numbers.written)
    returned = seen + torch.einsum("aso,asof->af", w - w.detach(), features)
    module.tell(returned).sum().backward()
    assert torch.allclose(module.ask.weight.grad, got, atol=1e-5)


def test_the_picks_learn_which_operator_the_text_calls_for():
    """The state says only which operator is meant; the digits must come from the
    exact side, on pairs never trained on."""
    torch.manual_seed(0)
    module = registry.lookup("operators", "arithmetic")(_config())
    cue, read = torch.randn(3, 32), torch.nn.Linear(32, 11 * 4)
    optimizer = torch.optim.Adam([*module.parameters(), *read.parameters()], 1e-2)
    draw = random.Random(0)

    def batch(held_out, size=64):
        texts, kinds, goals = [], [], []
        while len(texts) < size:
            a, b, k = draw.randint(10, 99), draw.randint(1, 99), draw.randrange(3)
            if a < b or ((a * 7 + b) % 5 == 0) != held_out:
                continue
            c = [a + b, a - b, a * b][k]
            texts.append(f"{a} {b} ".rjust(8))
            kinds.append(k)
            digits = [int(d) + 1 for d in str(c)]
            goals.append(digits + [0] * (4 - len(digits)))
        module.begin(_ids(*texts), torch.full((size, 1), 7))
        out = read(module(cue[kinds].unsqueeze(1)) - cue[kinds].unsqueeze(1))
        return out.view(size, 4, 11), torch.tensor(goals)

    for _ in range(250):
        logits, goals = batch(held_out=False)
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), goals.flatten()
        ).backward()
        optimizer.step()
    with torch.no_grad():
        logits, goals = batch(held_out=True)
    assert (logits.argmax(-1) == goals).all(-1).float().mean() > 0.95


def test_hindsight_pulls_toward_the_operators_that_end_in_the_next_number():
    module = _module().train()
    text = "20 5 = 100 "
    module.begin(_ids(text), torch.arange(len(text)).view(1, -1))
    state = torch.randn(1, len(text), 32)
    module(state)
    place = module._numbers.target.eq(100).nonzero()
    assert len(place)  # positions that go on to read 100
    before = module._weights.detach().clone()
    loss = module.hindsight(len(text))
    optimizer = torch.optim.SGD([module.ask.weight], 1.0)
    loss.backward()
    optimizer.step()
    module(state)
    swaps, _ = module._swaps(module._picks[-1])
    good = swaps == module._numbers.target.view(-1, 1, 1)
    assert good.any()
    assert (module._weights * good).sum() > (before * good).sum()
    module.release()
    assert module.hindsight(1) is None


# --- in the model --------------------------------------------------------------


def _model(**overrides):
    torch.manual_seed(0)
    return PraxisForCausalLM(_config(**overrides))


def test_the_model_starts_as_the_model_without_it():
    fast, plain = _model().eval(), _model(operators="none").eval()
    missing, unexpected = plain.load_state_dict(fast.state_dict(), strict=False)
    assert not missing and all("operators" in k for k in unexpected)
    ids = _ids("12 + 30 = 42. 7 times 6 is 42.")
    with torch.no_grad():
        torch.manual_seed(1)
        a = fast(input_ids=ids).logits
        torch.manual_seed(1)
        b = plain(input_ids=ids).logits
    assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("encoder", [None, "byte_latent_conv"])
def test_no_logit_depends_on_later_text(encoder):
    extra = {} if encoder is None else dict(encoder_type=encoder)
    model = _model(**extra).eval()
    with torch.no_grad():
        (
            model.model.decoder.operators.tell.weight.normal_()
            if hasattr(model, "model")
            else model.decoder.operators.tell.weight.normal_()
        )
    a, b = "12 + 30 = 42 and 9 * 9 = 81 ok", "12 + 30 = 42 and 9 * 7 = 63 no"
    cut = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
    with torch.no_grad():
        torch.manual_seed(1)
        one = model(input_ids=_ids(a)).logits
        torch.manual_seed(1)
        two = model(input_ids=_ids(b)).logits
    assert torch.allclose(one[:, : cut - 1], two[:, : cut - 1], atol=1e-4)
    assert not torch.allclose(one[:, cut:], two[:, cut:], atol=1e-4)


def test_a_trained_forward_reports_its_picks():
    model = _model().train()
    ids = _ids("12 + 30 = 42. 7 times 6 is 42.")
    outputs = model(input_ids=ids, labels=ids[:, 1:].contiguous())
    outputs.loss.backward()
    metrics = model.decoder.get_metrics()
    picks = [v for k, v in metrics.items() if k.startswith("operators/pick_")]
    assert len(picks) == 11 and abs(sum(picks) - 1) < 1e-5
    for key in (
        "read_size",
        "flips",
        "answer_right",
        "answer_reachable",
        "answer_copied",
    ):
        assert f"operators/{key}" in metrics, key
    assert metrics["operators/answer_reachable"] > 0


def test_the_exam_is_correct_and_the_probe_reads_it():
    for text, answers in exam():
        for start, stop in answers:
            line = text[:stop].split(b"\n")[-1].decode()
            left, right = line.split(" = ")
            assert eval(left) == int(right) == int(text[start:stop])
    model = _model().eval()
    with torch.no_grad():
        model.decoder.operators.tell.weight.normal_()
        model.decoder.operators.ask.weight.normal_(0, 5)
    torch.manual_seed(1)
    costs = operators_costs(model, _ids("12 + 30 = 42 ok", "7 and 8 make 15"))
    assert set(costs) == {
        f"val_operators_{k}"
        for k in ("swap", "exam_right", "exam_right_off", "exam_swap", "exam_idle")
    }
    assert all(torch.isfinite(v) for v in costs.values())
    assert (
        costs["val_operators_exam_swap"] != 0 and costs["val_operators_exam_idle"] != 0
    )
    assert not model.decoder.operators.off and not model.decoder.operators.idling


def test_a_tokenizer_without_bytes_is_refused():
    with pytest.raises(ValueError, match="byte-level"):
        check_tokenizer("arithmetic", object())
    check_tokenizer("none", object())
    check_tokenizer("arithmetic", SimpleNamespace(byte_offset=0))
    with pytest.raises(ValueError, match="sequential decoder"):
        registry.lookup("decoders", "parallel_mean")(
            _config(decoder_type="parallel_mean", halting_type=None)
        )


def test_no_method_shadows_the_base_module():
    """``nn.Module._apply`` moves a model between devices; a method of that name
    here would break it only on a GPU."""
    own = {name for name in vars(OperatorLoop) if not name.startswith("__")}
    assert own & set(dir(torch.nn.Module)) <= {"forward", "extra_repr"}
    _module().to(torch.float64)


def test_the_compiler_never_sees_a_tensor_sized_by_the_text():
    """How many numbers a batch holds changes every step, and the model compiles
    with static shapes: anything traced here would compile again for each batch."""
    for name in ("begin", "forward", "hindsight", "_summarize"):
        assert getattr(getattr(OperatorLoop, name), "_torchdynamo_disable", False), name
