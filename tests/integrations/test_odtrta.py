"""The odtrta integration: keyed documents stay whole, per-token results
align back to odtrta's answer spans, and the trainer scores keyed tokens."""

import importlib.util
import re
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from praxis.data.datasets.message_queue import MessageQueueManager

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_integration():
    if "staging_odtrta" in sys.modules:
        return sys.modules["staging_odtrta"]
    spec = importlib.util.spec_from_file_location(
        "staging_odtrta", REPO_ROOT / "integrations/odtrta/__init__.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["staging_odtrta"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def integration():
    pytest.importorskip("odtrta")
    return _load_integration()


def _session(tokenizer, block_size=256):
    from staging_odtrta.session import Session

    return Session("factored", 7, tokenizer, block_size)


def _pack_all(tokenizer, docs, block_size, rows=4):
    """Every document through the packer, as (input_ids, doc_keys) batches."""
    mq = MessageQueueManager(tokenizer, block_size, enable_chat_validation=False)
    for d in docs:
        mq.add_document(d)
    while mq.message_queue or mq._held_whole:
        b = mq.get_batch(rows)
        yield torch.stack(b["batch"]), torch.stack(b["doc_keys"])


def _filler(n):
    """Unkeyed documents long enough to leave awkward gaps in a row."""
    return [
        {
            "messages": [{"role": "assistant", "content": "filler text " * (5 + 7 * i % 23)}],
            "metadata": {},
        }
        for i in range(n)
    ]


def test_keyed_documents_are_never_split(integration, default_tokenizer):
    session = _session(default_tokenizer)
    keyed = [session.next_document() for _ in range(60)]
    docs = [d for pair in zip(keyed, _filler(60)) for d in pair]
    lengths = {k: len(p.ids) for k, p in session.pending.items()}
    seen = set()
    for _, keys in _pack_all(default_tokenizer, docs, 256):
        for row in keys:
            for k in row.unique().tolist():
                if k == 0:
                    continue
                where = (row == k).nonzero().flatten()
                assert k not in seen, "a keyed document appeared in two rows"
                seen.add(k)
                assert where[-1] - where[0] + 1 == len(where), "keyed tokens not contiguous"
                assert len(where) in (lengths[k], lengths[k] - 1)
    assert seen == set(lengths)


def test_answer_roles_cover_exactly_the_answer(integration, default_tokenizer):
    from odtrta import rebuild

    session = _session(default_tokenizer)
    for _ in range(80):
        session.next_document()
    for p in session.pending.values():
        answer = "".join(
            default_tokenizer.decode([t]) for t, r in zip(p.ids, p.roles) if r == "answer"
        )
        assert answer == rebuild(p.doc_id).answer().replace(" ", "") or answer == rebuild(
            p.doc_id
        ).answer()


def _reports(session, batches, flip=None):
    out = []
    for x, keys in batches:
        mask = keys[:, 1:] != 0
        n = int(mask.sum())
        hit = torch.ones(n, dtype=torch.bool)
        if flip is not None:
            # Position i of the flattened scored tokens is target (row, col+1).
            rows, cols = mask.nonzero(as_tuple=True)
            for i, (r, c) in enumerate(zip(rows.tolist(), cols.tolist())):
                p = session.pending.get(int(keys[r, c + 1]))
                if p is not None and flip(p, keys[r], c + 1):
                    hit[i] = False
        scored = {"mask": mask, "loss": torch.zeros(n), "hit": hit}
        out += session.reports_from_batch(x, keys, scored)
    return out


def _index_in_doc(p, key_row, pos):
    """Index into the document's own tokens of row position ``pos``."""
    k = int(key_row[pos])
    where = (key_row == k).nonzero().flatten()
    offset = len(p.ids) - len(where)  # 1 when packed without its leading BOS
    return offset + int((where == pos).nonzero())


def _role_at(p, key_row, pos):
    return p.roles[_index_in_doc(p, key_row, pos)]


def _framing_away_from_answer(p, key_row, pos):
    """A framing token that isn't the one closing the answer (which exact
    match checks too: the answer must stop where it should)."""
    i = _index_in_doc(p, key_row, pos)
    return p.roles[i] == "framing" and p.roles[i - 1] != "answer"


@pytest.mark.parametrize("which", ["none", "answer", "framing", "closing"])
def test_exact_match_follows_the_answer_tokens(integration, default_tokenizer, which):
    session = _session(default_tokenizer)
    docs = [session.next_document() for _ in range(40)] + _filler(20)
    batches = list(_pack_all(default_tokenizer, docs, 256))
    flips = {
        "none": None,
        "answer": lambda p, row, pos: _role_at(p, row, pos) == "answer",
        "framing": _framing_away_from_answer,
        "closing": lambda p, row, pos: _role_at(p, row, pos) != "answer"
        and p.roles[_index_in_doc(p, row, pos) - 1] == "answer",
    }
    reports = _reports(session, batches, flips[which])
    assert len(reports) == 40
    correct = [r["correct"] for r in reports]
    if which in ("answer", "closing"):
        assert not any(correct)
    else:
        assert all(correct)


def test_reports_reach_the_stream_and_the_calibration(integration, default_tokenizer):
    session = _session(default_tokenizer)
    docs = [session.next_document() for _ in range(30)]
    reports = _reports(session, list(_pack_all(default_tokenizer, docs, 256)))
    session.report(reports)
    metrics = session.metrics()
    assert metrics["count/reports/train"] == 30
    assert "calibration/advantage" in metrics
    state = session.state_dict()
    fresh = _session(default_tokenizer)
    fresh.load_state_dict(state)
    assert fresh.metrics()["count/reports/train"] == 30


def test_inert_without_the_flag(integration):
    from staging_odtrta.main import Integration
    from praxis.integrations.base import IntegrationSpec

    spec = IntegrationSpec.from_file(REPO_ROOT / "integrations/odtrta/spec.yaml")
    plugin = Integration(spec)
    plugin.initialize(Namespace(odtrta=None), "/nonexistent")
    assert plugin.provide_dataset(None, 0) is None
    assert plugin.provide_callbacks(Namespace(), "/nonexistent") == []


def test_probe_mode_trains_on_nothing(integration, default_tokenizer):
    from staging_odtrta.main import Integration
    from praxis.integrations.base import IntegrationSpec

    spec = IntegrationSpec.from_file(REPO_ROOT / "integrations/odtrta/spec.yaml")
    plugin = Integration(spec)
    plugin.initialize(Namespace(odtrta="probe", seed=1, block_size=256, batch_size=4), "/x")
    assert plugin.provide_dataset(default_tokenizer, 1) is None
    assert plugin.session is not None
    assert len(plugin.provide_callbacks(Namespace(), "/x")) == 1
    with pytest.raises(ValueError):
        Integration(spec).initialize(Namespace(odtrta="nonsense"), "/x")


def test_trainer_scores_only_keyed_targets():
    from praxis.trainers.backpropagation import BackpropagationTrainer

    torch.manual_seed(0)
    logits = torch.randn(2, 6, 5)
    input_ids = torch.randint(0, 5, (2, 6))
    doc_keys = torch.tensor([[0, 0, 3, 3, 3, 0], [0, 0, 0, 0, 0, 0]])
    stub = SimpleNamespace(scores_next_token=True)
    out = BackpropagationTrainer._score_keyed_tokens(
        stub, {"doc_keys": doc_keys}, SimpleNamespace(logits=logits), input_ids
    )
    # Targets at positions 2, 3 and 4 of row 0, predicted from positions 1-3.
    assert out["mask"].sum() == 3
    expected = torch.nn.functional.cross_entropy(logits[0, 1:4], input_ids[0, 2:5], reduction="none")
    assert torch.allclose(out["loss"], expected)
    assert torch.equal(out["hit"], logits[0, 1:4].argmax(-1) == input_ids[0, 2:5])
    assert BackpropagationTrainer._score_keyed_tokens(
        stub, {}, SimpleNamespace(logits=logits), input_ids
    ) is None


class _Continues:
    """A stand-in model whose greedy generation continues the true document,
    with the token after the answer's last token, plus ``shift``, swapped for
    a wrong one (no swap when ``shift`` is None)."""

    def __init__(self, encodings, shift=None):
        self.documents = encodings  # Encoded, as the probe made them
        self.shift = shift
        self.param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self.param])

    def generate(self, prompt, generation_config):
        p = prompt[0].tolist()
        enc = next(e for e in self.documents if e.ids[: len(p)] == p)
        end = min(len(p) + generation_config.max_new_tokens, len(enc.ids))
        out = list(enc.ids[:end])
        if self.shift is not None:
            at = max(i for i, r in enumerate(enc.roles) if r == "answer") + self.shift
            if at < len(out):
                out[at] = (out[at] + 1) % 256
        return torch.tensor([out])


def _held_out(session, n=12):
    docs = []
    while len(docs) < n:
        docs += session.stream.sample(8, split="eval")
    return docs[:n]


@pytest.mark.parametrize("shift", [None, 0, 1, 2], ids=["none", "answer", "closing", "after"])
def test_generation_probe_checks_the_answer_and_where_it_stops(
    integration, default_tokenizer, monkeypatch, shift
):
    import staging_odtrta.callback as callback

    session = _session(default_tokenizer)
    encodings = []

    def recording(*args):
        enc = callback_encode(*args)
        encodings.append(enc)
        return enc

    callback_encode = callback.encode
    monkeypatch.setattr(callback, "encode", recording)
    docs = _held_out(session)
    out = callback.generated_reports(session, _Continues(encodings, shift), docs)
    assert len(out) >= len(docs) // 2  # the rest are longer than one row
    assert len(out) + session.counts["probe_skipped"] == len(docs)
    correct = [r["correct"] for _, r in out]
    # Past the token after the answer, nothing is generated or checked.
    assert all(correct) if shift in (None, 2) else not any(correct)


FAMILIES = {
    "plain": ({}, True),
    "byte_latent_conv": ({"encoder_type": "byte_latent_conv"}, True),
    "calm": ({"encoder_type": "calm"}, False),
    "diffusion": (
        {"diffusion_type": "masked", "mask_token_id": 1000, "diffusion_steps": 4, "attention_type": "self_attention"},
        False,
    ),
    "coarse_to_fine": (
        {
            "vocab_size": 264,
            "byte_vocab_size": 256,
            "byte_offset": 0,
            "hidden_size": 32,
            "embed_size": 32,
            "num_queries": 1,
            "head_size": 16,
            "num_layers": 2,
            "encoder_type": "byte_latent_conv_coarse_to_fine",
            "attention_type": "self_attention",
            "encoding": "rope",
            "block_size": 512,
            "max_position_embeddings": 4096,
            "mtp_type": None,
            "pad_token_id": None,
        },
        False,
    ),
}


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_model_family_is_probed(integration, default_tokenizer, family):
    """Families with next-token logits are scored from them; the rest can't
    be, and are probed by generating instead, which has to run for them."""
    from praxis import PraxisConfig, PraxisForCausalLM
    from praxis.trainers.backpropagation import BackpropagationTrainer
    from staging_odtrta.callback import generated_reports

    over, scores = FAMILIES[family]
    cfg = dict(
        vocab_size=1024,
        hidden_size=64,
        embed_size=64,
        num_heads=2,
        depth=2,
        max_length=512,
        decoder_type="sequential",
        classifier_type="forward",
        tokenizer_type="byte_level",
        encoder_type=None,
    )
    cfg.update(over)
    torch.manual_seed(0)
    model = PraxisForCausalLM(PraxisConfig(**cfg)).eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
    trainer = BackpropagationTrainer(
        model, optimizer, torch.optim.lr_scheduler.ConstantLR(optimizer), {"batch_size": 2}
    )
    assert trainer.scores_next_token is scores
    if not scores:
        session = _session(default_tokenizer, block_size=512)
        docs = _held_out(session, n=2)
        out = generated_reports(session, model, docs)
        assert out is not None and len(out) == 2


def test_validation_probes_by_generating_when_logits_cant_score(
    integration, default_tokenizer, monkeypatch, tmp_path
):
    import staging_odtrta.callback as callback

    session = _session(default_tokenizer, block_size=512)
    encodings = []
    real_encode = callback.encode

    def recording(*args):
        enc = real_encode(*args)
        encodings.append(enc)
        return enc

    monkeypatch.setattr(callback, "encode", recording)
    holder = SimpleNamespace(session=session)
    cb = callback.OdtrtaCallback({"batch_size": 2}, holder, str(tmp_path))
    logged = {}
    pl_module = SimpleNamespace(
        scores_next_token=False,
        model=_Continues(encodings),
        log_dict=lambda metrics, **k: logged.update(metrics),
    )
    trainer = SimpleNamespace(sanity_checking=False, global_step=5)
    cb.on_validation_epoch_end(trainer, pl_module)
    assert session.metrics()["count/reports/eval"] >= callback.GENERATED_DOCS
    probes = {k: v for k, v in logged.items() if k.startswith("val_odtrta/probe/")}
    assert probes and all(v == 1.0 for v in probes.values())


def test_every_card_matches_what_a_run_logs(integration, default_tokenizer, monkeypatch, tmp_path):
    """Train-step and validation logs from the callback, against each card's
    key pattern: a card whose pattern matches nothing never draws."""
    import re

    import staging_odtrta.callback as callback
    from staging_odtrta.charts import CHARTS

    session = _session(default_tokenizer, block_size=256)
    holder = SimpleNamespace(session=session)
    cb = callback.OdtrtaCallback({"batch_size": 2}, holder, str(tmp_path))
    logged = {}
    log = lambda metrics, **k: logged.update(metrics)  # noqa: E731

    docs = [session.next_document() for _ in range(40)] + _filler(10)
    for i, (x, keys) in enumerate(_pack_all(default_tokenizer, docs, 256)):
        mask = keys[:, 1:] != 0
        n = int(mask.sum())
        scored = {"mask": mask, "loss": torch.zeros(n), "hit": torch.ones(n, dtype=torch.bool)}
        pl_module = SimpleNamespace(scored_tokens=scored, log_dict=log)
        trainer = SimpleNamespace(global_step=10 * (i + 1))
        cb.on_train_batch_end(trainer, pl_module, None, {"input_ids": x, "doc_keys": keys}, i)

    encodings = []
    real_encode = callback.encode

    def recording(*args):
        enc = real_encode(*args)
        encodings.append(enc)
        return enc

    monkeypatch.setattr(callback, "encode", recording)
    pl_module = SimpleNamespace(scores_next_token=False, model=_Continues(encodings), log_dict=log)
    cb.on_validation_epoch_end(SimpleNamespace(sanity_checking=False, global_step=99), pl_module)

    assert not any(k.startswith(("odtrta/eval/", "odtrta/gap/", "val_odtrta/eval/")) for k in logged)
    assert 0 < logged["odtrta/praxis/token_share"] <= 1
    for chart in CHARTS:
        if chart["key"].startswith(SEARCH_CARDS):
            continue  # only --odtrta-search logs these; see the search tests
        if chart.get("key_pattern"):
            pattern = re.compile(chart["key_pattern"])
            assert any(pattern.search(k) for k in logged), f"{chart['title']} matches nothing"
        else:
            assert chart["key"] in logged, f"{chart['title']} has no series"


def test_integration_cards_reach_the_research_registry(integration):
    from praxis.integrations.loader import IntegrationLoader
    from staging_odtrta.charts import CHARTS
    from staging_odtrta.main import Integration
    from praxis.integrations.base import IntegrationSpec

    loader = IntegrationLoader.__new__(IntegrationLoader)
    spec = IntegrationSpec.from_file(REPO_ROOT / "integrations/odtrta/spec.yaml")
    loader.loaded_integrations = {"odtrta": Integration(spec)}
    assert loader.get_metric_charts() == CHARTS


SEARCH_CARDS = ("odtrta_search", "odtrta_best_of")


def _cards_match(metrics, prefix):
    from staging_odtrta.charts import CHARTS

    for chart in CHARTS:
        if chart["key"].startswith(prefix):
            pattern = re.compile(chart["key_pattern"])
            assert any(pattern.search(k) for k in metrics), f"{chart['title']} matches nothing"


def _serpent_trainer(block_size=512):
    from praxis import PraxisConfig, PraxisForCausalLM
    from praxis.optimization.indexed_state import IndexedScheduleFree
    from praxis.trainers.backpropagation import BackpropagationTrainer

    torch.manual_seed(0)
    model = PraxisForCausalLM(
        PraxisConfig(
            vocab_size=1024,
            hidden_size=64,
            embed_size=64,
            num_heads=2,
            depth=2,
            max_length=block_size,
            decoder_type="sequential",
            classifier_type="forward",
            tokenizer_type="byte_level",
            encoder_type=None,
            activation="serpent",
        )
    )
    optimizer = IndexedScheduleFree(torch.optim.SGD(model.parameters(), lr=1e-3), momentum=0.9, r=0)
    trainer = BackpropagationTrainer(
        model, optimizer, torch.optim.lr_scheduler.ConstantLR(optimizer), {"batch_size": 2}
    )
    return model, optimizer, trainer


def test_a_kept_frequency_step_survives_the_schedule_free_swap(integration):
    from staging_odtrta.search import shift_optimizer_state

    p = torch.nn.Parameter(torch.randn(8))
    twin = torch.nn.Parameter(p.detach().clone())
    opts = []
    for q in (p, twin):
        from praxis.optimization.indexed_state import IndexedScheduleFree

        opt = IndexedScheduleFree(torch.optim.SGD([q], lr=0.1), momentum=0.9, r=0)
        opt.train()
        q.grad = torch.ones_like(q)
        opt.step()
        opt.eval()
        opts.append(opt)
    delta = torch.full((8,), 0.25)
    with torch.no_grad():
        p.add_(delta)
    shift_optimizer_state(opts[0], p, delta)
    for opt in opts:
        opt.train()
    assert torch.allclose(p.detach(), twin.detach() + delta, atol=1e-6)


def test_frequency_search_keeps_or_withdraws_exactly(integration, default_tokenizer):
    from staging_odtrta.search import ARMS, FrequencySearch, frequency_params

    model, optimizer, trainer = _serpent_trainer()
    session = _session(default_tokenizer, block_size=512)
    x = torch.randint(0, 256, (2, 64))
    model(input_ids=x)  # materializes the lazy frequencies
    params = frequency_params(model)
    assert params, "a serpent model has frequencies to search"
    optimizer.train()
    loss = model(input_ids=x, labels=x[..., 1:].contiguous()).loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    optimizer.eval()
    model.eval()
    before = [p.detach().clone() for p in params]
    search = FrequencySearch("dissonance", seed=3)
    with torch.inference_mode():  # where the trainer runs validation hooks
        from staging_odtrta.callback import pack_probe

        text_batch, _ = pack_probe(session, 2, torch.device("cpu"))  # any validation-shaped batch
        metrics = search.step(session, trainer, text_batch, step=10, rows=2)
    for arm in ARMS:
        assert f"val_odtrta/search/gain/{arm}" in metrics
        assert f"val_odtrta/search/kept/{arm}" in metrics
    assert 0.0 <= metrics["val_odtrta/search/roughness"] <= 1.0
    _cards_match(metrics, "odtrta_search")
    moved = any(not torch.equal(b, p.detach()) for b, p in zip(before, params))
    assert moved == bool(metrics["val_odtrta/search/accepted"])


def test_bare_flags_parse_and_search_turns_on_odtrta(integration):
    from praxis.cli.core.parser import PraxisArgumentParser
    from praxis.integrations.base import IntegrationSpec
    from staging_odtrta.main import DEFAULT_MODE, Integration

    spec = IntegrationSpec.from_file(REPO_ROOT / "integrations/odtrta/spec.yaml")
    plugin = Integration(spec)
    parser = PraxisArgumentParser()
    plugin.add_cli_args(parser)
    args = parser.parse_args(["--odtrta", "--odtrta-search"])
    assert (args.odtrta, args.odtrta_search) == (DEFAULT_MODE, "dissonance")
    args = parser.parse_args(["--odtrta-search"])
    assert (args.odtrta, args.odtrta_search) == (None, "dissonance")

    args = Namespace(odtrta=None, odtrta_search="dissonance", seed=1, block_size=256, batch_size=4)
    plugin.initialize(args, "")
    assert plugin.settings["mode"] == DEFAULT_MODE
    assert plugin.settings["search"] == "dissonance"


def test_best_of_n_reads_greedy_and_samples(integration, default_tokenizer):
    from staging_odtrta.search import best_of_n

    model, _, _ = _serpent_trainer()
    session = _session(default_tokenizer, block_size=512)
    out = best_of_n(session, model.eval(), _held_out(session, n=3))
    assert set(out) == {"val_odtrta/best_of/greedy", "val_odtrta/best_of/sample", "val_odtrta/best_of/any"}
    assert out["val_odtrta/best_of/any"] >= out["val_odtrta/best_of/sample"]
    _cards_match(out, "odtrta_best_of")


def test_every_tool_call_runs_on_the_praxis_calculator(integration):
    """A call learned from odtrta has to run at inference: the calculator
    returns, as text, exactly the result the document trained on."""
    from odtrta.generate import build, make_id
    from odtrta.space import CellSpace

    from praxis.tools import call_tool

    space = CellSpace()
    tools = [c for c in space.train + space.heldout_level if c.framing.startswith("tool.")]
    tasks = set()
    for i, cell in enumerate(tools[::3]):
        doc = build(make_id(cell, i))
        call = doc.messages[1].tool_call
        result = call_tool(call["name"], call["arguments"])
        assert str(result) == doc.parts[2].content, (doc.id, call, result)
        tasks.add(cell.task)
    assert tasks == {t.split(".", 1)[1] for t in space.tasks}
