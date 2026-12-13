---
# The outer representation read through the attention sinks, for a run that
# builds both: ghostmax at the head and dropoff at the tip. Sibling of
# rim-sinks-head. A run with neither sink gets no paragraph and no mask
# figure.
section: rim
order: 10
requires:
  thread: blind_watchmaking
  uses_ghostmax: [true]
  uses_dropoff: [true]
---

The two attention sinks of Section~\ref{sec:definitions} mirror the two
objectives in the same geometry. Ghostmax is a zero sink at the head of every
attention row - positionless, always reachable, the place a query falls back to
when the past holds nothing it needs. Dropoff, when enabled, is a zero sink at
the tip - positioned on the most recent token, the place that forces a query off
the easiest signal so it cannot simply copy the present. A sink that absorbs at
the start and a sink that injects at the end: together they pull the model
toward the boundaries of what it can see and away from the comfortable middle.
We call the result the \textit{outer representation} - the model is incentivized
at the head and the tail, the edges of the window, rather than along its
interior. It is the complement of both standard regimes
(Figure~\ref{fig:masks}): causal learning is interior-running, masked learning
is interior-filling, and this learns the rim.
