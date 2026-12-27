"""Fast weights: state written during the forward pass and read later in it.

A profile names what writes and how the writes are routed. The decoder holds one
:class:`~praxis.fast_weights.base.FastWeights` and applies it to the block input at
every loop of the solve. Each kind of fast weights is a package in here with a registry
namespace of its own:

- :mod:`praxis.fast_weights.hinge_weights`: the positions the model got wrong write.
- :mod:`praxis.fast_weights.cluster_weights`: every position writes, into groups shared
  by all text.

:class:`~praxis.fast_weights.base.Together` runs several in one solve.
"""

from functools import partial

from praxis import registry
from praxis.fast_weights.base import FastWeights, Together

__all__ = ["FastWeights", "Together"]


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
    entries={"none": no_fast_weights},
)

# Every kind has a namespace of its own, and all of their profiles are offered here.
for _kind in ("hinge_weights", "cluster_weights"):
    _profiles = registry.namespace(_kind)
    for _key, _profile in _profiles.items():
        registry.register("fast_weights", _key, _profile, _profiles.describe(_key))

registry.register(
    "fast_weights",
    "hinge_clustered",
    partial(Together, kinds=("hinge_sharpened", "cluster_smeans")),
    (
        "hinge_sharpened and cluster_smeans in one solve, sharing one enclave: what this "
        "document got wrong, and what positions like this one get wrong in all text."
    ),
)

registry.register(
    "fast_weights",
    "hinge_regraded_clustered",
    partial(Together, kinds=("hinge_regraded", "cluster_smeans")),
    (
        "hinge_clustered with hinge_regraded in place of hinge_sharpened: the cache "
        "keeps what still surprises the enclave."
    ),
)

registry.register(
    "fast_weights",
    "hinge_absorbed_clustered",
    partial(Together, kinds=("hinge_absorbed", "cluster_smeans")),
    (
        "hinge_novel_clustered with hinge_absorbed in place of hinge_novel: what the "
        "weights have learned leaves the cache, and the enclave only admits."
    ),
)
registry.register(
    "fast_weights",
    "hinge_novel_clustered",
    partial(Together, kinds=("hinge_novel", "cluster_smeans")),
    (
        "hinge_clustered with hinge_novel in place of hinge_sharpened: the cache keeps "
        "only what the rest of it cannot stand in for."
    ),
)
