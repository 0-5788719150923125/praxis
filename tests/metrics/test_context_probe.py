"""The contextualization probe: the index, the two reads, and the depth states."""

import torch

from praxis.metrics.context_probe import (
    contextualization,
    depth_states,
    read_depths,
    retrieval_mrr,
    roc_auc,
    standardize,
    token_span,
)
from praxis.tokenizers.byte_level import ByteLevelTokenizer

SENTENCES = (
    ("He sat on the bank of the river.", 14, 18),
    ("She robbed the bank on Friday.", 15, 19),
    ("The bank raised its rates.", 4, 8),
    ("Fish rested near the muddy bank.", 27, 31),
    ("I like a good mean average.", 14, 18),
    ("What do you mean by that?", 12, 16),
    ("He was mean to the dog.", 7, 11),
    ("The mean of the data is ten.", 4, 8),
)


def test_a_static_embedding_reads_zero_and_noise_reads_one():
    groups = torch.arange(8).repeat_interleave(5)
    static = torch.randn(8, 16)[groups]
    assert contextualization(standardize(static), groups) < 1e-9
    noise = torch.randn(40, 16)
    assert abs(contextualization(standardize(noise), groups) - 1.0) < 0.25


def test_groups_too_small_to_read_are_left_out():
    groups = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2])
    x = standardize(torch.randn(9, 4))
    assert contextualization(x, groups) is not None
    assert contextualization(x, groups, min_size=5) is None


def test_auc_counts_ties_as_half():
    labels = torch.tensor([1, 1, 0, 0])
    assert roc_auc(torch.tensor([0.9, 0.8, 0.1, 0.2]), labels) == 1.0
    assert roc_auc(torch.ones(4), labels) == 0.5


def test_a_partner_ranked_first_scores_one():
    units = torch.eye(4)
    units[1] = units[0]
    assert retrieval_mrr(units, torch.tensor([[0, 1]])) == 1.0


def test_a_byte_span_lands_after_the_bos_token():
    tokenizer = ByteLevelTokenizer()
    text, start, end = SENTENCES[0]
    ids, first, last = token_span(tokenizer, text, start, end)
    assert tokenizer.decode(ids[first:last]) == "bank"
    assert ids[0] == tokenizer.bos_token_id


def _check_states(model, tokenizer, depth_calls):
    states = depth_states(model.eval(), tokenizer, SENTENCES)
    assert states is not None and len(states) == depth_calls + 1
    assert all(s.shape[0] == len(SENTENCES) for s in states)
    lemmas = (0, 0, 0, 0, 1, 1, 1, 1)
    pairs = ((0, 3, 1), (1, 2, 1), (0, 1, 0), (5, 4, 0), (6, 7, 0), (4, 7, 1))
    for read in read_depths(states, lemmas, pairs):
        assert 0.0 <= read["index"] <= 2.0
        assert 0.0 <= read["separation"] <= 1.0
        assert 0.0 < read["retrieval"] <= 1.0


def test_a_token_level_model_is_read_at_every_depth():
    from praxis import PraxisConfig, PraxisForCausalLM

    tokenizer = ByteLevelTokenizer()
    config = PraxisConfig(
        vocab_size=tokenizer.vocab_size, hidden_size=32, embed_size=32, depth=2
    )
    _check_states(PraxisForCausalLM(config), tokenizer, depth_calls=2)


def test_a_byte_latent_model_is_read_over_its_patches():
    from praxis import PraxisConfig, PraxisForCausalLM

    tokenizer = ByteLevelTokenizer()
    config = PraxisConfig(
        vocab_size=256,
        hidden_size=32,
        embed_size=32,
        num_heads=4,
        depth=2,
        max_length=128,
        decoder_type="sequential",
        encoder_type="byte_latent",
    )
    _check_states(PraxisForCausalLM(config), tokenizer, depth_calls=2)
