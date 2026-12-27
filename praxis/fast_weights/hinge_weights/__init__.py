"""Hinge weights: fast weights written only by the positions the model got wrong.

Every position is graded on the next input, and the ones inside the margin, the
support vectors, write their correction for later positions to read. The profiles
differ in how the grade is taken, what is kept after the document ends, and what
the kept vectors decide. ``hinge.py`` is the module; the rest are its parts.
"""

from functools import partial

from praxis import registry
from praxis.fast_weights.hinge_weights.hinge import HingeWeights
from praxis.registry import Entry

__all__ = ["HingeWeights"]

registry.declare(
    "hinge_weights",
    doc=(
        "Fast weights written only by the positions the model got wrong. Offered "
        "under ``--fast-weights`` with the other kinds."
    ),
    entries={
        "hinge": Entry(
            partial(HingeWeights, routing="all"),
            (
                "Each position predicts the next position's input and is graded by "
                "a multi-class hinge against every input it has seen. Only the "
                "positions inside the margin write their correction; later "
                "positions read the corrections back. The hinge is never a "
                "training loss, and the read starts at zero."
            ),
        ),
        "hinge_tempered": Entry(
            partial(HingeWeights, routing="all", grade="tempered"),
            (
                "hinge with the write weight taken from cross-entropy over the same "
                "candidates, one learned temperature per head: hot heads write only "
                "their misses (the hinge at margin zero), cool heads let every "
                "position write. Each head decides how selective its memory is."
            ),
        ),
        "hinge_witnessed": Entry(
            partial(HingeWeights, routing="all", grade="tempered", witness=16),
            (
                "hinge_tempered, with every position's write decision also recorded "
                "in a 16-point constellation that moves only by running averages in "
                "the forward pass, never by gradient. Later positions read the "
                "record through a learned map that starts at zero."
            ),
        ),
        "hinge_enclave": Entry(
            partial(
                HingeWeights,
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
                HingeWeights,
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
                HingeWeights,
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
                HingeWeights,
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
                HingeWeights,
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
        "hinge_sharpened": Entry(
            partial(
                HingeWeights,
                routing="all",
                grade="ranked",
                window=True,
                bend=True,
                witness=16,
                cache=64,
                exchange=True,
                effort=True,
                ghosts=True,
                sharp=True,
            ),
            (
                "hinge_ghosted, and a position picks which of its document's corrections "
                "to read. The read is a softmax over how well each fits, against taking "
                "nothing, where the profiles before it take a little of every one."
            ),
        ),
        "hinge_regraded": Entry(
            partial(
                HingeWeights,
                routing="all",
                grade="ranked",
                window=True,
                bend=True,
                witness=16,
                cache=64,
                exchange=True,
                effort=True,
                ghosts=True,
                sharp=True,
                regrade=True,
            ),
            (
                "hinge_sharpened, and the cache lets go of the set that surprises the "
                "enclave least as it is now, where the profiles before it let go of the "
                "cheapest. Each member keeps its next input and a sample of the inputs "
                "it had seen, so the enclave can grade it again."
            ),
        ),
        "hinge_novel": Entry(
            partial(
                HingeWeights,
                routing="all",
                grade="ranked",
                window=True,
                bend=True,
                witness=16,
                cache=64,
                exchange=True,
                effort=True,
                ghosts=True,
                sharp=True,
                novelty=True,
            ),
            (
                "hinge_sharpened, and the cache keeps only what the rest of it cannot "
                "stand in for: every member whose correction the others fit better than "
                "it fits itself leaves, whatever its age, where the profiles before it "
                "let go of the cheapest set."
            ),
        ),
        "hinge_absorbed": Entry(
            partial(
                HingeWeights,
                routing="all",
                grade="ranked",
                window=True,
                bend=True,
                witness=16,
                cache=64,
                exchange=True,
                effort=True,
                ghosts=True,
                sharp=True,
                novelty=True,
                even_writes=True,
                absorb=True,
            ),
            (
                "hinge_novel, and a member also leaves once the model reads its text as "
                "well as ordinary text: its lesson is in the weights. The enclave now "
                "only chooses what the cache admits, and every write of a document "
                "counts the same."
            ),
        ),
        "hinge_hashed": Entry(
            partial(HingeWeights, routing="hashed"),
            (
                "hinge with each write stored in one head, chosen by a fixed random "
                "hash of its target, so the heads carry uneven loads."
            ),
        ),
    },
)
