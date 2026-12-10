"""Vision: images as conditioning, trained with the model (praxis/vision)."""

import base64
import copy
import io
import threading

import pytest
import torch

from praxis import PraxisConfig, registry
from praxis.data.datasets.message_queue import MessageQueueManager
from praxis.data.formatters.image import format_image_conversation
from praxis.metrics.image_probe import conditioned_targets, image_swap_gain
from praxis.modeling import PraxisForCausalLM
from praxis.vision.images import (
    decode_data_url,
    load_image,
    split_message_images,
    stack_row_images,
)

SIZE, PATCH = 32, 8
PROFILES = [key for key in registry.namespace("vision") if key != "none"]


def _png(color=(200, 30, 30), size=(48, 24)) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _model(vision="vit", encoder_type=None, **fields) -> PraxisForCausalLM:
    base = dict(
        vocab_size=512,
        hidden_size=64,
        embed_size=64,
        num_heads=4,
        num_layers=1,
        depth=2,
        dropout=0.0,
        tokenizer_type="byte_level",
        decoder_type="sequential",
        attention_type="self_attention",
        encoder_type=encoder_type,
        vision_type=vision,
        image_size=SIZE,
        image_patch_size=PATCH,
        vision_depth=2,
    )
    base.update(fields)
    torch.manual_seed(0)
    return PraxisForCausalLM(PraxisConfig(**base))


def _batch(rows=2, length=48, slots=2):
    torch.manual_seed(1)
    ids = torch.randint(0, 256, (rows, length))
    images = torch.randint(0, 256, (rows, slots, 3, SIZE, SIZE), dtype=torch.uint8)
    offsets = torch.full((rows, slots), -1, dtype=torch.long)
    offsets[0, 0] = 0
    offsets[1, 0] = 20
    offsets[1, 1] = 20
    return ids, images, offsets


def _open_gate(model, value=1.0):
    with torch.no_grad():
        model.vision.fusion.gate.fill_(value)


# ------------------------------------------------------------------------------
# The model
# ------------------------------------------------------------------------------


@pytest.mark.parametrize("encoder_type", [None, "byte_latent_conv"])
@pytest.mark.parametrize("profile", PROFILES)
def test_profiles_train_and_load_back(profile, encoder_type):
    model = _model(profile, encoder_type).train()
    _open_gate(model, 0.5)
    ids, images, offsets = _batch()
    out = model(
        input_ids=ids,
        labels=ids[:, 1:].contiguous(),
        images=images,
        image_offsets=offsets,
    )
    assert torch.isfinite(out.loss)
    out.loss.backward()
    grads = [p.grad for p in model.vision.encoder.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    metrics = model.vision.training_metrics()
    assert metrics["vision_images"] == 3.0
    assert 0.0 < metrics["vision_image_attention"] <= 1.0
    if model.vision.objective is not None:
        assert metrics["vision_reconstruction"] > 0
    model.load_state_dict(copy.deepcopy(model.state_dict()))


def test_a_closed_gate_leaves_the_text_model_unchanged():
    model = _model().eval()
    ids, images, offsets = _batch()
    with torch.no_grad():
        plain = model(input_ids=ids).logits
        seen = model(input_ids=ids, images=images, image_offsets=offsets).logits
    assert torch.equal(plain, seen)


@pytest.mark.parametrize("encoder_type", [None, "byte_latent_conv"])
def test_an_image_informs_only_tokens_at_or_past_its_offset(encoder_type):
    """Changing an image placed at token 30 may move the logits that predict
    token 30 onward, and nothing before them or in the other row."""
    model = _model(encoder_type=encoder_type).eval()
    _open_gate(model)
    torch.manual_seed(2)
    ids = torch.randint(0, 256, (2, 64))
    images = torch.randint(0, 256, (2, 1, 3, SIZE, SIZE), dtype=torch.uint8)
    offsets = torch.tensor([[30], [-1]])
    other = images.clone()
    other[0, 0] = 255 - other[0, 0]
    with torch.no_grad():
        base = model(input_ids=ids, images=images, image_offsets=offsets).logits
        moved = model(input_ids=ids, images=other, image_offsets=offsets).logits
    delta = (moved - base).abs().amax(dim=-1)
    assert delta[0, :29].max() <= 1e-5  # logit t predicts token t + 1
    assert delta[1].max() <= 1e-5
    assert delta[0, 29:].max() > 1e-4


def test_an_image_stays_inside_its_document():
    model = _model().eval()
    _open_gate(model)
    torch.manual_seed(3)
    ids = torch.randint(0, 256, (1, 60))
    blocks = torch.cat(
        [torch.full((1, 20), 1), torch.full((1, 20), 2), torch.full((1, 20), 3)], dim=1
    )
    images = torch.randint(0, 256, (1, 1, 3, SIZE, SIZE), dtype=torch.uint8)
    offsets = torch.tensor([[20]])
    other = 255 - images
    with torch.no_grad():
        base = model(
            input_ids=ids, block_ids=blocks, images=images, image_offsets=offsets
        ).logits
        moved = model(
            input_ids=ids, block_ids=blocks, images=other, image_offsets=offsets
        ).logits
    delta = (moved - base).abs().amax(dim=-1)[0]
    assert delta[:20].max() <= 1e-5
    assert delta[20:40].max() > 1e-4
    assert delta[40:].max() <= 1e-5


def test_generation_reads_the_conditioned_images_on_its_own_thread():
    model = _model().eval()
    _open_gate(model)
    ids = torch.randint(0, 256, (1, 24))
    pixels = model.vision.prepare([_png()])
    assert pixels.shape == (1, 3, SIZE, SIZE)
    seen = {}
    with torch.no_grad():
        plain = model(input_ids=ids).logits
        with model.vision.conditioned(pixels):
            conditioned = model(input_ids=ids).logits

            def other_thread():
                with torch.no_grad():
                    seen["logits"] = model(input_ids=ids).logits

            worker = threading.Thread(target=other_thread)
            worker.start()
            worker.join()
        after = model(input_ids=ids).logits
    assert not torch.allclose(plain, conditioned)
    assert torch.equal(plain, seen["logits"])
    assert torch.equal(plain, after)


def test_generate_runs_with_images():
    model = _model().eval()
    _open_gate(model)
    pixels = model.vision.prepare([_png()])
    ids = torch.randint(0, 256, (1, 12))
    with model.vision.conditioned(pixels):
        out = model.generate(ids, max_new_tokens=4, do_sample=False)
    assert out.shape[1] == 16


def test_vision_refuses_what_it_cannot_place():
    with pytest.raises(ValueError, match="trunk position"):
        _model(
            encoder_type="byte_latent_conv_coarse_to_fine",
            attention_type="self_attention",
        )
    with pytest.raises(ValueError, match="Mono-Forward"):
        _model(mono_type="layer")
    model = _model()
    with pytest.raises(ValueError, match="--image-size"):
        model.vision.encode(torch.zeros(1, 3, SIZE * 2, SIZE * 2, dtype=torch.uint8))


def test_image_swap_gain_reads_a_batch():
    model = _model().train()
    _open_gate(model)
    ids, images, offsets = _batch()
    targets = conditioned_targets(ids, None, offsets)
    assert targets[0].all() and not targets[1, :19].any() and targets[1, 19:].all()
    gain = image_swap_gain(
        model, {"input_ids": ids, "images": images, "image_offsets": offsets}
    )
    assert isinstance(gain, float)


# ------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------

TURNS = [
    {"user": "How many cubes?", "assistant": "2.", "source": "clevr"},
    {"user": "Is the sphere red?", "assistant": "Yes.", "source": "clevr"},
]


def test_the_formatter_keeps_images_beside_the_messages():
    doc = format_image_conversation(
        {"images": [{"bytes": _png(), "path": None}], "texts": TURNS},
        ["images", "texts"],
        None,
    )
    assert len(doc["images"]) == 1 and doc["images"][0].startswith(b"\x89PNG")
    roles = [m["role"] for m in doc["messages"]]
    assert roles == ["system", "developer", "user", "assistant", "user", "assistant"]
    empty = format_image_conversation({"images": [], "texts": TURNS}, ["images", "texts"], None)
    assert empty["messages"] == []


def test_the_packer_places_images_at_their_documents(prose_tokenizer):
    doc = format_image_conversation(
        {"images": [{"bytes": _png(), "path": None}], "texts": TURNS},
        ["images", "texts"],
        None,
    )
    length = len(MessageQueueManager(prose_tokenizer, 4096).encode(doc)[0])
    manager = MessageQueueManager(
        prose_tokenizer, block_size=length + length // 2, enable_chat_validation=False
    )
    for _ in range(3):
        manager.add_document(dict(doc))
    batch = manager.get_batch(batch_size=2)
    first, second = batch["images"]
    # Row 0: the first document at 0, the second where it starts (cut short).
    assert [offset for offset, _ in first] == [0, length]
    # Row 1 opens on the second document's tail, which brings its image along.
    assert [offset for offset, _ in second][0] == 0
    blocks = batch["block_ids"][0]
    assert int(blocks[0]) != int(blocks[length])


def test_images_stack_per_row_with_empty_slots():
    stacked = stack_row_images([[(0, _png()), (9, _png())], [], [(3, b"junk")]], SIZE)
    images, offsets = stacked
    assert images.shape == (3, 2, 3, SIZE, SIZE) and images.dtype == torch.uint8
    assert offsets.tolist() == [[0, 9], [-1, -1], [-1, -1]]
    assert stack_row_images([[], []], SIZE) is None


def test_load_image_letterboxes_without_cropping():
    pixels = load_image(_png(color=(0, 0, 255), size=(64, 16)), 32)
    assert pixels.shape == (3, 32, 32)
    assert pixels[:, 16, 16].tolist() == [0, 0, 255]  # the image, centered
    assert pixels[:, 0, 16].tolist() == [128, 128, 128]  # the pad above it


def test_chat_messages_give_up_their_images():
    url = "data:image/png;base64," + base64.b64encode(_png()).decode()
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": "What color?"},
            {"type": "image_url", "image_url": {"url": url}},
        ]},
        {"role": "assistant", "content": "Red."},
    ]
    text, images = split_message_images(messages)
    assert text[0]["content"] == "What color?" and text[1]["content"] == "Red."
    assert images == [_png()]
    with pytest.raises(ValueError, match="data: URLs"):
        decode_data_url("https://example.com/cat.png")


# ------------------------------------------------------------------------------
# Chat
# ------------------------------------------------------------------------------


def _chat_turn():
    url = "data:image/png;base64," + base64.b64encode(_png()).decode()
    return [{"role": "user", "content": [
        {"type": "text", "text": "What color?"},
        {"type": "image_url", "image_url": {"url": url}},
    ]}]


def test_a_chat_turn_with_an_image_reaches_the_model(prose_tokenizer, monkeypatch):
    from praxis.inference import Generator
    from praxis.web.utils.formatters import generate_from_messages

    model = _model(vocab_size=1024)
    _open_gate(model)
    held = []
    original = model.vision.conditioned

    def spy(pixels):
        held.append(pixels.shape)
        return original(pixels)

    monkeypatch.setattr(model.vision, "conditioned", spy)
    generator = Generator(model, prose_tokenizer, device="cpu", synchronous=True)
    reply = generate_from_messages(
        _chat_turn(), generator, prose_tokenizer, max_new_tokens=4, timeout=60
    )
    assert reply is not None
    assert held == [(1, 3, SIZE, SIZE)]


def test_a_model_without_vision_refuses_a_pasted_image(prose_tokenizer):
    from praxis.inference import Generator
    from praxis.web.utils.formatters import generate_from_messages

    generator = Generator(
        _model("none", vocab_size=1024), prose_tokenizer, device="cpu", synchronous=True
    )
    with pytest.raises(ValueError, match="no vision module"):
        generate_from_messages(_chat_turn(), generator, prose_tokenizer, timeout=5)


# ------------------------------------------------------------------------------
# Discord
# ------------------------------------------------------------------------------


def _discord_bot(reads_images):
    import asyncio
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    path = Path(__file__).resolve().parents[2] / "integrations" / "discord" / "main.py"
    spec = importlib.util.spec_from_file_location("discord_integration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    me = SimpleNamespace(id=1, display_name="Praxis")
    ada = SimpleNamespace(id=2, display_name="Ada")

    def attachment(id, data, filename="a.png", content_type="image/png"):
        async def read():
            return data

        return SimpleNamespace(
            id=id, filename=filename, content_type=content_type, size=len(data), read=read
        )

    history = [
        SimpleNamespace(author=me, content="look", attachments=[attachment(9, _png())]),
        SimpleNamespace(author=ada, content="old", attachments=[attachment(1, _png())]),
        SimpleNamespace(author=ada, content="notes", attachments=[
            attachment(2, b"%PDF-1.7", "notes.pdf", "application/pdf")]),
        SimpleNamespace(author=ada, content="<@1> what color?", attachments=[
            attachment(3, _png()), attachment(4, b"junk", "fake.png")]),
    ]

    class Channel:
        async def history(self, limit):
            for msg in reversed(history):
                yield msg

    generator = SimpleNamespace(backend=SimpleNamespace(reads_images=reads_images))
    bot = module.DiscordBot("token", "Praxis", generator, tokenizer=None)
    bot.client = SimpleNamespace(user=me)
    seen = []
    bot._call_generator = lambda messages: seen.append(messages) or "Red."
    message = SimpleNamespace(channel=Channel())
    assert asyncio.run(bot._generate_response(message)) == "Red."
    return module, seen[0]


def test_discord_sends_the_newest_readable_images_as_content_parts():
    from praxis.vision.images import split_message_images

    _, messages = _discord_bot(reads_images=True)
    assert [m["role"] for m in messages[2:]] == ["assistant", "user", "user", "user"]
    assistant, old, notes, ask = messages[2:]
    assert isinstance(assistant["content"], str)  # the bot's own image is not read
    assert isinstance(notes["content"], str)  # neither is a PDF
    assert ask["content"][0]["type"] == "text"
    assert ask["content"][0]["text"].endswith("what color?")
    _, images = split_message_images(messages)
    assert images == [_png(), _png()]  # old + ask; the junk "png" is dropped


def test_discord_on_a_text_only_run_ignores_attachments():
    _, messages = _discord_bot(reads_images=False)
    assert all(isinstance(m["content"], str) for m in messages)

