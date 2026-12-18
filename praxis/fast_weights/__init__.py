"""Fast weights: state written during the forward pass and read later in it.

A profile names what writes and how the writes are routed. The decoder holds
one module, applies it to the block input at every loop of the solve, and hands
it the forward's decoder input at the start (``begin``) and takes it back at the
end (``release``).
"""

from functools import partial

from praxis import registry
from praxis.fast_weights.hinge import HingeFastWeights
from praxis.registry import Entry


def no_fast_weights(config) -> None:
    """No state is written during the forward pass."""
    return None


registry.declare(
    "fast_weights",
    title="Fast weights",
    doc=(
        "Each profile names what writes, what is written and how writes are "
        "routed. Needs the sequential decoder, which hands the module its input."
    ),
    entries={
        "none": no_fast_weights,
        "hinge": Entry(
            partial(HingeFastWeights, routing="all"),
            (
                "Each position predicts the next position's input and is graded by "
                "a multi-class hinge against every input it has seen. Only the "
                "positions inside the margin write their correction; later "
                "positions read the corrections back. The hinge is never a "
                "training loss, and the read starts at zero."
            ),
        ),
        "hinge_tempered": Entry(
            partial(HingeFastWeights, routing="all", grade="tempered"),
            (
                "hinge with the write weight taken from cross-entropy over the same "
                "candidates, one learned temperature per head: hot heads write only "
                "their misses (the hinge at margin zero), cool heads let every "
                "position write. Each head decides how selective its memory is."
            ),
        ),
        "hinge_witnessed": Entry(
            partial(HingeFastWeights, routing="all", grade="tempered", witness=16),
            (
                "hinge_tempered, with every position's write decision also recorded "
                "in a 16-point constellation that moves only by running averages in "
                "the forward pass, never by gradient. Later positions read the "
                "record through a learned map that starts at zero."
            ),
        ),
        "hinge_enclave": Entry(
            partial(
                HingeFastWeights,
                routing="all",
                grade="ranked",
                window=True,
                bend=True,
                witness=16,
            ),
            (
                "Each position is graded by a next-input predictor held as running "
                "statistics, which no gradient reaches, and writes its correction in "
                "proportion to the seen inputs that beat the true one. A document's "
                "misses bend the predictor for the rest of it. Each head "
                "reads writes through its own one-sided window over their age. A "
                "forecast of the grade, its surprise, the agreement among "
                "corrections and a witness's record reach the model through maps "
                "that start at zero."
            ),
        ),
        "hinge_cached": Entry(
            partial(
                HingeFastWeights,
                routing="all",
                grade="ranked",
                window=True,
                bend=True,
                witness=16,
                cache=64,
            ),
            (
                "hinge_enclave with a cache that outlives the document. The positions "
                "that surprised the enclave most are stored as one variable-length "
                "set with the text that made them, 64 sets in all. A learned map has "
                "to spell that text from the stored vectors, and what it makes of "
                "them is what every later document reads, through a map that starts "
                "at zero. The set whose loss would cost least is replaced."
            ),
        ),
        "hinge_exchange": Entry(
            partial(
                HingeFastWeights,
                routing="all",
                grade="ranked",
                window=True,
                bend=True,
                witness=16,
                cache=64,
                exchange=True,
            ),
            (
                "hinge_cached, and each position converses with the cache before it "
                "reads. Both sides apply one shared function from a vector to a "
                "vector, at the same moments, for up to 8 hops or until it no longer "
                "matters which side spoke first. Every stored vector also rehearses "
                "the exchange with its own set closed, opening with its state and "
                "with its correction, so the other sets have to answer for it."
            ),
        ),
        "hinge_effort": Entry(
            partial(
                HingeFastWeights,
                routing="all",
                grade="ranked",
                window=True,
                bend=True,
                witness=16,
                cache=64,
                exchange=True,
                effort=True,
            ),
            (
                "hinge_exchange, and every position buys its own loops of the solve, "
                "plus any extra work its layers put up for sale (the longer reads of "
                "``--attention-type infini_reach``). "
                "The cached vectors keep what that work once bought them, in bits; "
                "a position bids what its nearest vectors gained, and the price is "
                "the one at which the bids spend a set budget: low, medium, high or "
                "max, an eighth, a quarter, half or all of the loops. Each purchase "
                "writes one new support vector that the position's later loops read. "
                "Needs the equilibrium halting profile."
            ),
        ),
        "hinge_ghosted": Entry(
            partial(
                HingeFastWeights,
                routing="all",
                grade="ranked",
                window=True,
                bend=True,
                witness=16,
                cache=64,
                exchange=True,
                effort=True,
                ghosts=True,
            ),
            (
                "hinge_effort, and what the cache answers leaves it in five versions: as "
                "it is, as the model edits it, and as three ghosts, the same numbers "
                "moved and sign-flipped by the quaternion units. A Siamese judge scores "
                "each against the state, and a hinge passes on the best. The judge is "
                "taught on the stored vectors alone, where the true correction is known, "
                "so an answer gets through only as far as it can be told from itself in "
                "the wrong seats."
            ),
        ),
        "hinge_hashed": Entry(
            partial(HingeFastWeights, routing="hashed"),
            (
                "hinge with each write stored in one head, chosen by a fixed random "
                "hash of its target, so the heads carry uneven loads."
            ),
        ),
    },
)
