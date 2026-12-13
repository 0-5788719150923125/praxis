"""The predictive-state probe counts what a model tells apart, and nothing else."""

import math

import torch

from praxis.metrics.state_probe import (
    EPS_LADDER,
    REFERENCE_EPS,
    ROWS,
    dimension,
    greedy_net,
    hellinger_matrix,
    state_probe,
)

VOCAB = 64


def _batch(probs: torch.Tensor, targets: torch.Tensor):
    """Probabilities ``[ROWS, V]`` as aligned logits ``[1, ROWS, V]``."""
    return probs.clamp_min(1e-12).log().unsqueeze(0), targets.unsqueeze(0)


def _markov_source(states: int, seed: int = 0, peak: float = 0.9):
    """``states`` well-separated predictions, each peaked on its own token,
    with targets drawn from the prediction itself: a source of known size."""
    g = torch.Generator().manual_seed(seed)
    table = torch.full((states, VOCAB), (1 - peak) / (VOCAB - 1))
    table[torch.arange(states), torch.arange(states)] = peak
    which = torch.randint(0, states, (ROWS,), generator=g)
    probs = table[which]
    targets = torch.multinomial(probs, 1, generator=g).squeeze(-1)
    return probs, targets


def test_hellinger_matches_the_definition():
    g = torch.Generator().manual_seed(1)
    probs = torch.softmax(torch.randn(5, VOCAB, generator=g), dim=-1)
    got = hellinger_matrix(probs)
    for i in range(5):
        for j in range(5):
            want = math.sqrt(max(0.0, 1 - float((probs[i] * probs[j]).sqrt().sum())))
            assert abs(float(got[i, j]) - want) < 1e-4


def test_greedy_net_covers_every_position_within_eps():
    g = torch.Generator().manual_seed(2)
    probs = torch.softmax(2 * torch.randn(300, VOCAB, generator=g), dim=-1)
    distance = hellinger_matrix(probs)
    state = greedy_net(distance, 0.3)
    assert (state >= 0).all()
    # Each state's opener is its first member, and every member is within eps.
    for s in range(int(state.max()) + 1):
        members = (state == s).nonzero().squeeze(-1)
        assert (distance[members[0], members] <= 0.3).all()


def test_recovers_the_states_of_a_known_source():
    """S separated, correct predictions are S winning states, at every rung
    finer than their separation; one rung coarser and they merge."""
    probs, targets = _markov_source(8)
    stats = state_probe(*_batch(probs, targets), aligned=True)
    assert stats["val_state_count"] * ROWS == 8

    distance = hellinger_matrix(probs)
    gap = float(distance[distance > 1e-6].min())
    assert gap > REFERENCE_EPS  # the source is separated at the reference
    coarse = greedy_net(distance, gap + 1e-3)
    assert int(coarse.max()) + 1 < 8


def test_one_prediction_everywhere_is_no_pattern():
    """A model that says the marginal everywhere has one state, and it is the
    consensus itself, so it does not count."""
    probs = torch.full((ROWS, VOCAB), 1.0 / VOCAB)
    targets = torch.randint(0, VOCAB, (ROWS,))
    stats = state_probe(*_batch(probs, targets), aligned=True)
    assert stats["val_state_count"] == 0.0
    assert "val_state_dimension" not in stats


def test_confident_and_wrong_is_no_pattern():
    """Separated states whose targets never land on their peak lose to the
    consensus: they are told apart but predict nothing."""
    probs, _ = _markov_source(8)
    peak = probs.argmax(dim=-1)
    wrong = (peak + 1 + torch.randint(0, VOCAB - 9, (ROWS,))) % VOCAB
    wrong = torch.where(wrong < 8, wrong + 8, wrong)  # never any state's peak
    stats = state_probe(*_batch(probs, wrong), aligned=True)
    assert stats["val_state_count"] == 0.0


def test_dimension_reads_the_number_of_free_components():
    """Predictions spanning k free directions cover like (1/eps)^k, so a
    three-parameter family reads a higher dimension than a one-parameter one,
    and the one-parameter family reads near 1."""

    def family(k: int, seed: int = 3):
        g = torch.Generator().manual_seed(seed)
        basis = torch.randn(k, VOCAB, generator=g)
        theta = torch.rand(ROWS, k, generator=g) * 4 - 2
        probs = torch.softmax(theta @ basis, dim=-1)
        return probs, torch.multinomial(probs, 1, generator=g).squeeze(-1)

    one = state_probe(*_batch(*family(1)), aligned=True)["val_state_dimension"]
    three = state_probe(*_batch(*family(3)), aligned=True)["val_state_dimension"]
    assert 0.6 < one < 1.6
    assert three > one + 1.0


def test_dimension_needs_three_unsaturated_rungs():
    assert dimension([1] * len(EPS_LADDER)) is None
    assert dimension([ROWS] * len(EPS_LADDER)) is None
    # An untrained model: identical predictions that split at one fine scale.
    assert dimension([1, 1, 1, 1, 1, 2, 40]) is None
    counts = [2 ** (i + 1) for i in range(len(EPS_LADDER))]
    slope = dimension(counts)
    # Each rung is sqrt(2) finer and doubles the count: dimension 2.
    assert slope is not None and abs(slope - 2.0) < 0.05


def test_unreadable_batches_are_skipped():
    probs, targets = _markov_source(4)
    logits, labels = _batch(probs, targets)
    # Fewer scored positions than ROWS: padding and ignore labels are not read.
    padded = labels.clone()
    padded[0, :10] = -100
    assert state_probe(logits, padded, aligned=True) == {}
    padded = labels.clone()
    padded[0, :10] = 3
    assert state_probe(logits, padded, aligned=True, pad_id=3) == {}
    # Unaligned logits lose their last step, as the loss does.
    unaligned = torch.cat([logits, logits[:, :1]], dim=1)
    assert state_probe(unaligned, labels, aligned=False) == state_probe(
        logits, labels, aligned=True
    )
    # A vocabulary too large for the square-root matrix.
    assert state_probe(torch.zeros(1, ROWS, 8192), labels, aligned=True) == {}
    assert state_probe(None, labels) == {}
