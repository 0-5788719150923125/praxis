"""Cluster weights: fast weights that gather what was learned into groups.

Every position's correction joins the group of positions its state resembles, across all
text, and later positions read the averages of the groups near them. ``cluster.py`` is
the module, ``groups.py`` the store and ``smeans.py`` the clustering.
"""

from functools import partial

from praxis import registry
from praxis.fast_weights.cluster_weights.cluster import ClusterWeights
from praxis.registry import Entry

__all__ = ["ClusterWeights"]

registry.declare(
    "cluster_weights",
    doc=(
        "Fast weights that average what was learned over groups of similar positions, "
        "across all text. Offered under ``--fast-weights`` with the other kinds."
    ),
    entries={
        "cluster_smeans": Entry(
            partial(ClusterWeights, groups=2048),
            (
                "Each position's next input is predicted from its state by running "
                "statistics, and what that got wrong joins one of 2,048 groups of "
                "similar states. Later positions, in any document, read the usual "
                "correction of the groups near them, how badly such positions miss and "
                "how many there were, through maps that start at zero. The groups "
                "follow the stream, and s-means remakes them from recent positions "
                "whenever that predicts new text better. No gradient reaches a group."
            ),
        ),
    },
)
