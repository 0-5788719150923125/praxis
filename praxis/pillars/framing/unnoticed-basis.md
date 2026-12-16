---
# The first way to go unnoticed: a complete orthonormal basis changes nothing
# under a rotation-equivariant optimizer. The direct check is
# build/probe_logs/basis/check.py; the modular addition runs are
# build/probe_logs/modadd.
proofs: [proof-basis-indifference]
---

The original paper rested on this intuition: give a model waves to build with,
and it will build better than a model that must find its own materials. The
trouble is the layer that does the building. If it is trained, it can turn any
complete set of materials into any other, and it starts from a random mixture of
them anyway.
