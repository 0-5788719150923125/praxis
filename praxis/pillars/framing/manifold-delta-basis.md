---
# Section 3.2: how the delta's basis is sized (a complete sine basis per
# frequency axis) and the two diagnostics that say whether the room is used.
# Implementation detail of the delta, so gated on the run carrying one.
section: manifold
order: 26
requires:
  thread: blind_watchmaking
  has_field_delta: [true]
---

The delta needs degrees of freedom as well as magnitude.
Section~\ref{sec:scaling} counts configurations by the spread of a spectrum, so
a delta held to a handful of coefficients has nothing to spend however large the
grid it modulates. We therefore size its basis from the grid rather than by
hand: a complete sine basis on each frequency axis, so the envelope can reweight
the spectrum along features as well as along position, with the feature-axis
coefficients zero-initialized so the field is unchanged at step zero. The bound
stays on the tanh depth, a soft control that yields to data; a truncated basis
is a hard cap that cannot. Two diagnostics say whether the room is used: the
fraction of envelope coefficient energy on the feature axis, zero at
initialization, and the effective number of active modes, which starts at one.
If both stay at their initial values the completion bought nothing and the delta
was never the constraint, which would refute this paragraph.
