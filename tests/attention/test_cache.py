"""PraxisCache: cached decode must reproduce full-recompute outputs.

Covers the vanilla path (gpt2-1.yml), the Infini/Arc memory-state cache, and
the safe fallback for cache-less attentions (SelfAttention). The head-side
cache state of the harmonic heads is checked logit for logit in
tests/classifiers/test_harmonic.py.
"""

import pytest
import torch
from transformers import GenerationConfig

from praxis import PraxisConfig, PraxisForCausalLM, registry
from praxis.attention.cache import PraxisCache

PROMPT_LEN = 13  # deliberately not a multiple of the segment size
NEW_TOKENS = 12  # crosses at least one segment fold with window_size=8


def build_model(**overrides):
    torch.manual_seed(0)
    fields = dict(
        vocab_size=200,
        hidden_size=64,
        embed_size=64,
        depth=2,
        num_layers=2,
        num_heads=4,
        device="cpu",
        block_type="transformer",
        max_position_embeddings=256,
    )
    fields.update(overrides)
    return PraxisForCausalLM(PraxisConfig(**fields)).eval()


def greedy(model, ids, use_cache):
    with torch.no_grad():
        return model.generate(
            ids,
            generation_config=GenerationConfig(
                max_new_tokens=NEW_TOKENS, do_sample=False, use_cache=use_cache
            ),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        # gpt2-1.yml stack: vanilla MHA + learned absolute positions
        dict(attention_type="vanilla", embeddings="positional", encoding="nope"),
        # The default stack (alpha.yml): its prefill is a cached forward of
        # the whole prompt, not of one token.
        dict(attention_type="modular", encoding="rope"),
        dict(attention_type="infini", encoding="rope", window_size=8),
        dict(attention_type="arc", encoding="arc", window_size=8),
        # Memory-free Arc: a plain growing KV cache, no memory fold.
        dict(attention_type="arc_nomem", encoding="arc", window_size=8),
        dict(attention_type="arc_single_dropoff_nomem", encoding="arc", window_size=8),
        # SelfAttention never writes the cache; use_cache=True must still be
        # correct (full recompute each step), just without the speedup.
        dict(attention_type="causal", encoding="rope"),
        dict(attention_type="gated_delta"),
    ],
    ids=[
        "vanilla",
        "modular",
        "infini",
        "arc",
        "arc_nomem",
        "arc_single_dropoff_nomem",
        "causal",
        "gated_delta",
    ],
)
def test_cached_generate_matches_uncached(kwargs):
    model = build_model(**kwargs)
    ids = torch.randint(0, 200, (1, PROMPT_LEN))
    assert torch.equal(greedy(model, ids, False), greedy(model, ids, True))


def test_vanilla_cached_logits_match():
    """Step-by-step logit equivalence, not just argmax agreement."""
    model = build_model(
        attention_type="vanilla", embeddings="positional", encoding="nope"
    )
    ids = torch.randint(0, 200, (1, PROMPT_LEN))

    with torch.no_grad():
        full = model(input_ids=ids).logits

        cache = PraxisCache()
        prefill = model(input_ids=ids[:, :-1], past_key_values=cache).logits
        step = model(input_ids=ids[:, -1:], past_key_values=cache).logits

    torch.testing.assert_close(prefill, full[:, :-1], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(step, full[:, -1:], rtol=1e-4, atol=1e-5)


# ------------------------------------------------------------------------------
# which models may cache (PraxisForCausalLM.cache_refusal)
# ------------------------------------------------------------------------------

ATTENTION = sorted(registry.namespace("attention"))


def _perturbed(**overrides):
    """Random-init weights hide whole branches (zero-init gates): shake them."""
    model = build_model(**overrides)
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point():
                p.add_(0.2 * torch.randn_like(p))
    return model


def _stepped_logits(model, ids, prompt, step=1):
    """Logits for ``ids`` from a cached prefill of ``prompt`` tokens and then
    ``step`` tokens at a time."""
    cache = PraxisCache()
    out = [model(input_ids=ids[:, :prompt], past_key_values=cache).logits]
    for t in range(prompt, ids.size(1), step):
        out.append(model(input_ids=ids[:, t : t + step], past_key_values=cache).logits)
    return torch.cat(out, dim=1)


@pytest.mark.parametrize("key", ATTENTION)
def test_every_cache_the_check_allows_is_exact(key):
    """An attention the check lets cache must reproduce a full recompute logit
    for logit, with every branch awake. One that is refused never caches."""
    try:
        model = _perturbed(attention_type=key, num_layers=4, depth=4)
    except Exception as error:  # an entry with no working shape at this size
        pytest.skip(f"{key} does not build here: {error}")
    torch.manual_seed(0)
    ids = torch.randint(3, 200, (1, 40))
    if model.cache_refusal() is not None:
        assert "past_key_values" not in model.prepare_inputs_for_generation(ids)
        return
    with torch.no_grad():
        full = model(input_ids=ids).logits
        stepped = _stepped_logits(model, ids, prompt=30)
    torch.testing.assert_close(stepped, full, rtol=1e-4, atol=2e-4)


@pytest.mark.parametrize("prompt, step", [(30, 1), (2, 1), (17, 5)])
def test_gated_delta_cache(prompt, step):
    """The state and the convolution's tail carry the stream: a prompt shorter
    than the tail, and several tokens per step, included."""
    model = _perturbed(attention_type="gated_delta", num_layers=2)
    assert model.cache_refusal() is None
    torch.manual_seed(0)
    ids = torch.randint(3, 200, (1, 40))
    with torch.no_grad():
        full = model(input_ids=ids).logits
        stepped = _stepped_logits(model, ids, prompt, step)
    torch.testing.assert_close(stepped, full, rtol=1e-4, atol=2e-4)


@pytest.mark.parametrize(
    "overrides, reason",
    [
        # Each of these read the sequence some other way; differential and linear
        # used to raise when cached, the others to drift by tens of logits.
        (dict(attention_type="modular", stickbreaking=True), "ModularAttention"),
        (dict(attention_type="modular", mega=True), "ModularAttention"),
        (dict(attention_type="modular", differential=True), "ModularAttention"),
        (dict(attention_type="modular", linear=True), "ModularAttention"),
        (dict(attention_type="modular", meta=["use_thc"]), "ModularAttention"),
        # The hybrid's attention layer keeps no cache.
        (dict(attention_type="gated_delta_hybrid", num_layers=4), "SelfAttention"),
        (dict(attention_type="vanilla", halting_type="kl", depth=4), "halting"),
        (dict(attention_type="vanilla", memory_type="mag"), "memory"),
    ],
    ids=[
        "stickbreaking", "mega", "differential", "linear", "thc", "hybrid", "halting",
        "memory",
    ],
)
def test_refused_models_recompute(overrides, reason):
    model = _perturbed(**overrides)
    assert reason in (model.cache_refusal() or "")
    ids = torch.randint(3, 200, (1, PROMPT_LEN))
    assert torch.equal(greedy(model, ids, False), greedy(model, ids, True))
