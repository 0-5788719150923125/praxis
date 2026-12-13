---
# Information density, the measurement: the first probe came back flat, why
# that probe could not have seen the effect (its loop never settled), and the
# falsifier restated for a loop that does, in norm and in symbol occupancy.
# The run's own readings arrive through the density_profile and depth_tilt
# inlines. Ends on the question the flip-* fragments answer.
section: rim
order: 40
requires:
  thread: blind_watchmaking
---

Information density is a term and a conjecture, and its first measurement did
not support it. We built a probe that measured how far each position's hidden
state moves from one depth step to the next, grouped the positions into buckets
from head to tip, and compared each bucket with the average. On the one run it
was taken on, the profile came back flat: every bucket was within a percent of
the average. Symbol occupancy, read through a random partition standing in for
the learned codebook, leaned slightly toward the head - the opposite of the
prediction. Taken literally, the falsifier below fired, and we record that
rather than redefine the term around it.

That does not settle the question, because the probe never checked the one thing
the prediction depends on: whether its loop settled at all. The idea is about
where a recurrence \textit{stops} moving. A loop that never settles moves every
position by about the same amount at every step, harmonic or not, so a flat
profile is what any such loop would show. The probe also standardized each state
first, which hides the differences in scale between positions - exactly where
the attention sinks cited above show up. A fair test needs a loop that settles,
and the framework now has one: a recurrence solved to its fixed point, where how
far each position still moves can be read at every
step.\paperDensityProfile{}\paperDepthTiltSlope{}

So the falsifier stays, restated for a loop that settles. If density is pushed
to the edges of the window, early positions should settle toward a fixed point
while the tip keeps moving, and that gap should widen as the loop runs deeper.
The same shape should appear wherever a recurrence is harmonized, not only in
the depth loop here. Two controls make the reading fair. The first is the
untrained model, whose profile shows what the architecture produces before
anything is learned. The second is causality itself: each position inherits
whatever the positions before it have not yet settled, so a tip that settles
last is expected from error propagation alone. Only a gap that widens faster
than propagation explains counts as evidence for the hum and the chirp; one way
to measure that is to run the same solve with each position cut off from the
others. If the head and the tip move equally on a loop that settles, or the gap
widens no faster than propagation would widen it, the conjecture fails. Where an
adaptive-depth loop runs, the per-position halting distribution reads the same
profile through compute: early positions should halt early while the tip holds
out.

That falsifier, as first stated, has a blind spot, and closing it sharpens the
term. A deviation profile reads magnitude, and magnitude can miss the event: at
a decision boundary a single bit's worth of change - one neuron, one activation
value - can move the hidden state from one basin of the latent geometry to
another while remaining silent in norm. Density asks how much is carried at a
position; \textit{geometry} asks which shape is expressed there, and the second
is the coordinate system the architecture actually computes in. So the profile
must be read twice: in norm, and in \textit{symbol occupancy} - which cluster of
the learned codebook the state expresses (the centers of
Figure~\ref{fig:geometry}), per position, per depth step. In those coordinates
the prediction reads: the hop rate between symbols rises from head to tip and
steepens as the loop deepens. A silent flip that changes membership registers at
full weight regardless of magnitude, and the conjecture is now falsifiable in
both coordinate systems rather than escapable through either - flat in norm
\textit{and} flat in occupancy leaves it nothing to hide behind.

Where would such a flip come from?
