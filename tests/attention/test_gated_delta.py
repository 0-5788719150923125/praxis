"""Gated DeltaNet: the chunked rule against the token-by-token one, packed
documents kept apart, hybrid placement, and whole models in token and
byte-latent mode. Registry-wide checks (forward, causality, metrics) run in
test_registry.py."""

import copy

import pytest
import torch

from praxis import PraxisConfig
from praxis.attention.gated_delta import (
    GatedDeltaHybrid,
    GatedDeltaNet,
    _l2norm,
    attention_layers,
    chunk_gated_delta,
    recurrent_gated_delta,
)
from praxis.attention.self_attention import SelfAttention
from praxis.modeling import PraxisForCausalLM


def _rule_inputs(length, decay_scale, batch=2, heads=3, key_width=8, value_width=16):
    q = _l2norm(torch.randn(batch, length, heads, key_width)) * key_width**-0.5
    k = _l2norm(torch.randn(batch, length, heads, key_width))
    v = torch.randn(batch, length, heads, value_width)
    g = -decay_scale * torch.rand(batch, length, heads)
    beta = 2 * torch.rand(batch, length, heads)
    return q, k, v, g, beta


@pytest.mark.parametrize(
    "length, chunk, decay_scale",
    [(100, 16, 1.0), (130, 64, 1.0), (64, 64, 5.0), (7, 64, 0.1)],
)
def test_chunked_matches_recurrent(length, chunk, decay_scale):
    """Outputs, final state and every input's gradient, across partial chunks
    and strong decay."""
    torch.manual_seed(0)
    inputs = _rule_inputs(length, decay_scale)
    chunked = [x.clone().requires_grad_() for x in inputs]
    stepped = [x.clone().requires_grad_() for x in inputs]
    out_c, state_c = chunk_gated_delta(*chunked, chunk_size=chunk)
    out_s, state_s = recurrent_gated_delta(*stepped)
    weights = torch.randn_like(out_c)
    (out_c * weights).sum().backward()
    (out_s * weights).sum().backward()
    assert torch.allclose(out_c, out_s, atol=1e-5)
    assert torch.allclose(state_c, state_s, atol=1e-5)
    for a, b in zip(chunked, stepped):
        assert torch.allclose(a.grad, b.grad, atol=1e-4)


def _config(**fields):
    base = dict(hidden_size=32, num_heads=4, num_queries=1, dropout=0.0)
    base.update(fields)
    return PraxisConfig(**base)


def test_packed_documents_never_share_state():
    """Two documents packed in one row read exactly as each does alone: the
    decay resets at a document's first token and the convolution stops at it."""
    torch.manual_seed(0)
    layer = GatedDeltaNet(_config()).eval()
    first, second = torch.randn(1, 37, 32), torch.randn(1, 50, 32)
    packed = torch.cat([first, second], dim=1)
    block_ids = torch.cat(
        [torch.ones(1, 37, dtype=torch.long), torch.full((1, 50), 2)], dim=1
    )
    with torch.no_grad():
        together = layer(packed, block_ids=block_ids)[0]
        alone = torch.cat([layer(first)[0], layer(second)[0]], dim=1)
        unmarked = layer(packed)[0]
    assert torch.allclose(together, alone, atol=1e-5)
    # Without block_ids the second document does read the first.
    assert (unmarked[:, 37:] - alone[:, 37:]).abs().max() > 1e-3


def test_attention_layers():
    assert attention_layers(20) == {4, 9, 14, 19}  # olmicro 1.4B
    assert attention_layers(10) == {4, 9}
    assert attention_layers(6) == {2, 5}
    assert attention_layers(4) == {3}
    assert attention_layers(1) == {0}


def test_hybrid_needs_a_layer_index():
    with pytest.raises(ValueError, match="places its modules by layer index"):
        GatedDeltaHybrid(_config(attention_type="gated_delta_hybrid"))


def _model(**fields):
    base = dict(
        vocab_size=256,
        hidden_size=32,
        embed_size=32,
        num_heads=4,
        num_queries=1,
        num_layers=4,
        depth=4,
        dropout=0.0,
        tokenizer_type="byte_level",
        decoder_type="sequential",
        attention_type="gated_delta_hybrid",
    )
    base.update(fields)
    torch.manual_seed(0)
    return PraxisForCausalLM(PraxisConfig(**base))


@pytest.mark.parametrize("encoder_type", [None, "byte_latent_conv"])
def test_hybrid_model_trains(encoder_type):
    """Token and byte-latent mode: layers 0-2 Gated DeltaNet, layer 3
    self-attention, finite loss and gradients, and a checkpoint that loads back."""
    model = _model(encoder_type=encoder_type).train()
    mixers = (GatedDeltaNet, SelfAttention)
    kinds = [type(m) for m in model.modules() if isinstance(m, mixers)]
    assert kinds == [GatedDeltaNet] * 3 + [SelfAttention]
    ids = torch.randint(0, 256, (2, 64))
    out = model(input_ids=ids, labels=ids[:, 1:].contiguous())
    assert torch.isfinite(out.loss)
    out.loss.backward()
    layers = [m for m in model.modules() if isinstance(m, GatedDeltaNet)]
    grads = [p.grad for m in layers for p in m.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    model.load_state_dict(copy.deepcopy(model.state_dict()))


@pytest.mark.parametrize("encoder_type", [None, "byte_latent_conv"])
def test_hybrid_model_is_causal(encoder_type):
    model = _model(encoder_type=encoder_type).eval()
    torch.manual_seed(1)
    ids = torch.randint(0, 256, (2, 48))
    edited = ids.clone()
    edited[0, 30] = (edited[0, 30] + 1) % 256
    with torch.no_grad():
        base = model(input_ids=ids).logits
        moved = model(input_ids=edited).logits
    delta = (moved - base).abs().amax(dim=-1)
    assert delta[0, :30].max() <= 1e-5
    assert delta[1].max() <= 1e-5
    assert delta[0, 30:].max() > 0


def test_diffusion_refuses_the_hybrid():
    with pytest.raises(ValueError, match="carries state"):
        _model(diffusion_type="masked", mask_token_id=255)
