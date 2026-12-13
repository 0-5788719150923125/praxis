---
# The outer representation read through the attention sinks, for a run that
# builds ghostmax and not dropoff: the head of the rim only. Sibling of
# rim-sinks-both.
section: rim
order: 10
requires:
  thread: blind_watchmaking
  uses_ghostmax: [true]
  uses_dropoff: [false]
---

Ghostmax, the attention sink of Section~\ref{sec:definitions}, sits at the head
of every attention row - positionless, always reachable, the place a query falls
back to when the past holds nothing it needs. The full \textit{outer
representation} would pair it with a second sink at the tip, one that withholds
the newest token so a query cannot simply copy the present: a sink that absorbs
at the start and a sink that injects at the end, pulling the model toward the
edges of the window and away from its interior. This run does not build the tip
sink. Its attention is causal with an escape valve at the head
(Figure~\ref{fig:masks}): causal learning is interior-running, masked learning
is interior-filling, and of the rim this run reaches only the head.
