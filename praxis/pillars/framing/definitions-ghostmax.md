---
# Section 2, the ghostmax entry. Defined only where the run's attention
# normalizes with it (uses_ghostmax, read off the attention registry).
section: definitions
order: 5
requires:
  thread: blind_watchmaking
  uses_ghostmax: [true]
---

\textbf{Ghostmax.} Attention normalizes scores with \textit{ghostmax}
(softmax1,~\cite{miller2023}): the denominator is $1 + \sum_j e^{z_j}$ rather
than $\sum_j e^{z_j}$, equivalently a single positionless key prepended to every
row whose value vector is zero, so a head with nothing to match can go quiet
instead of averaging over irrelevant tokens (Section~\ref{sec:harmonic} develops
it). The boundary: a normalization that must sum to one over the real tokens has
no quiet state, and is not ghostmax here.
