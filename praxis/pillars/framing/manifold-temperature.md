---
# Section 3.3: sampling temperature as a position on the bias-variance
# manifold. The general claim; the mechanism that makes the dial literal is
# run-dependent and follows in manifold-temperature-{calm,halo}.
section: manifold
order: 40
requires:
  thread: blind_watchmaking
---

\subsection{Temperature as a coordinate, not as noise}

Sampling temperature is usually described as noise injection. On the
bias-variance manifold it is better described as a position dial
(Figure~\ref{fig:temperature}). At low temperature the model commits to the
learned rhythm - the high-bias corner. As temperature rises it explores within
the basin the harmonic constraints define - structured variance. Past a critical
point it begins to violate those constraints, which reads as either failure or
discovery depending on what you were hoping for.
