---
# Enables when the run's attention normalizes with ghostmax, asked of the
# attention registry (praxis.attention.uses_ghostmax, a class trait) rather
# than matched on profile names: a hand list here once read `causal`, which
# no resolved config carries, so every self_attention run lost this section.
section: harmonic
order: 25
requires:
  uses_ghostmax: [true]
proofs: [proof-ghostmax]
---

\subsection{A head that can attend to nothing}

Standard attention is forced to spend all of itself: softmax sums to one, so a
head must emit a full-magnitude average of its value vectors even when no key is
worth attending to. Praxis instead runs \emph{ghostmax} - the off-by-one softmax
of Miller~\cite{miller2023}, realized as a zero-valued ghost token prepended to
every key/value sequence. The weight on real tokens is then strictly less than
one and falls toward zero when nothing matches (Lemma~\ref{prf:proof-ghostmax}):
the head may attend to nothing.

The escape valve was first proposed for \emph{precision}, not poetry: a head
with no way to say ``no match'' dumps its forced weight somewhere, producing the
activation outliers that wreck low-bit quantization. The ghost removes them.

This matters for a harmonic model specifically. A standing wave is built from
superposed components, and a head with no off switch injects a forced average
into the residual stream at every position - broadband energy the field must
then cancel. The sink lets attention go quiet where there is no signal, so the
harmonic field is shaped against silence rather than against noise the head was
obligated to emit. Dampening is not a side effect here; it is the mechanism by
which the geometry is allowed to stay clean.

\paperGhostmaxFigure
