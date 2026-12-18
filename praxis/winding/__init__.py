"""Winding: a memory of the order things came in, kept as a place on a folded loop.

The decoder hands the module its input once per forward and applies it to the block
input at every loop of the solve.
"""

from praxis import registry
from praxis.registry import Entry
from praxis.winding.figure_eight import FigureEight


def no_winding(config) -> None:
    """No route is kept."""
    return None


registry.declare(
    "winding",
    title="Winding",
    doc=(
        "A route every document walks, one dial per patch, read back at several "
        "coarsenesses. It remembers order. Needs the sequential decoder."
    ),
    entries={
        "none": no_winding,
        "figure_eight": Entry(
            FigureEight,
            (
                "Two loops that share a point, one standing up out of the other's "
                "plane. Each patch sets one signed number per group: above zero goes "
                "round the first loop, below zero round the second. Turns about two "
                "axes do not commute, so where a document ends up depends on the order "
                "of its trips. A position reads that route coarse to fine: the whole of "
                "it, then 8 points 16, 4 and 1 patches apart, through a pattern it "
                "picks. Under ``--fast-weights hinge_effort`` the stored support "
                "vectors sell the finer looks and help pick the pattern."
            ),
        ),
    },
)
