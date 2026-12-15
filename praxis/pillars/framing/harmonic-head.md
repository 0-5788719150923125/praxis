---
# The harmonic head described as code, with its audit of 2026-12-12
# (next/harmony.md holds the earlier runs). Rendered only for a run that
# builds a field.
requires:
  has_harmonic_field: [true]
---

\subsection{The harmonic head}

This is the part we would keep if we could keep only one. The head multiplies
the model's last hidden states by a standing wave over position and feature
before reading them out: \[ h \;\mapsto\; h\,\bigl(1 + b\bigr), \qquad b[t,d]
\;=\; \mathrm{IRFFT2}\!\left(a[f_t,f_d]\, e^{\,i\varphi[f_t,f_d]}\, /\,
f^{\alpha}\right). \] The amplitudes $a$ are learned. The phases $\varphi$ are
not: each is fixed at the start by Weyl's equidistribution
theorem~\cite{weyl1916} at $2\pi\,\mathrm{frac}(f_t\pi + f_d e)$, so the same
waves describe every input for the life of the model. A conditional form of the
head adds an offset to the amplitudes computed from each position's own past,
and starts with that offset at zero.

It is a good idea, and as we first reported it, it was doing almost nothing. An
audit in December 2026 found that the field's size at the start of training was
about 0.7\% of the features it multiplied, that the optimizer was shrinking it
from there, and that a missing sine term made the wave the mirror image of
itself across the feature axis. The readout behind it did the learning. We had
described the physics of a wave that the model could barely hear.

Those three faults are fixed. With the readout frozen, the repaired field can
learn a planted pattern by itself. Whether a language model is better for having
it is the question the original paper was about, and it is still open.
