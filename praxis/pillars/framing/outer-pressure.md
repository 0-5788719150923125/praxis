---
# Section 4, "The outer representation": the heading and the opening claim,
# that this architecture places its learning pressure at the ends of the
# window. How the ends get pinned is run-dependent and follows in
# outer-objectives-*.
section: outer-opening
order: 10
requires:
  thread: blind_watchmaking
---

\subsection{The outer representation}

There is a third way to read what this architecture trains for, orthogonal to
the bias-variance manifold and to the Koopman dynamics: not \textit{how} it
represents, but \textit{where in the sequence the learning pressure falls}. A
standard causal model carries a next-token objective at every position; it
learns the running interior, the representation as it unfolds one step at a
time. A masked model hides interior positions and learns to fill them in; it
learns the inner representation by infilling. Both place their pressure inside
the window. This architecture places it at the \textit{ends}.
