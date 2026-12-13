---
# Section 2, the dropoff entry: the tip sink, the dual of ghostmax. Defined
# only where the run builds it (uses_dropoff).
section: definitions
order: 6
requires:
  thread: blind_watchmaking
  uses_dropoff: [true]
---

\textbf{Dropoff.} \textit{Dropoff} is the matched dual of ghostmax. Where the
ghost is a zero sink at the \textit{start} of a row that \textit{absorbs} error,
dropoff is a zero sink at the \textit{tip} - the most recent position - that
\textit{injects} it. In its feature-wise form the value at the causal tip is
scaled by an envelope $1 - e^{-(T-1-t)\,r_d}$ that is zero at the last position
and recovers backward at a per-feature rate $r_d$, so the model cannot lean on
the newest token and is pressed to carry its prediction in earlier structure.
``Backward'' here is the recurrent-depth axis, not sequence time: a causal pass
never flows future to past. The boundary, and the present status: this run
trains with dropoff, but it remains a standing hypothesis, not yet a measured
result, and is dropoff only if mass demonstrably migrates off the tip.
