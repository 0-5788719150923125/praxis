---
# Enables when the run uses a ghostmax-bearing attention. The off-by-one softmax
# gives a head an escape valve, which dampens harmonic noise.
#
# The patterns matter and were wrong: the list used to be the bare names
# [causal, infini, arc], and fnmatch without a wildcard is an EXACT match - so
# every abstractinator run, which uses `arc_single_dropoff_nomem`, rendered the
# paper WITHOUT this section while using the mechanism it describes. Only
# `beta.yml` (a bare `arc`) ever matched.
#
# Enumerated rather than globbed as `arc*`, because that would also catch
# `arc_ssog*`, which deliberately has NO ghost - its logits are log-densities,
# and a zero-logit ghost would take roughly half a Gaussian field's mass (see
# praxis/attention/ssog.py). `kaleido*` DOES carry it: unit-scale mirror logits
# give the ghost ~2% of the mass, so the objection does not transfer, and it is
# applied as one sigmoid on the log-sum-exp rather than a materialized column.
section: harmonic
order: 25
requires:
  attention_type: [causal, infini, arc, arc_dropoff*, arc_single*, arc_nomem, kaleido*]
proofs: [proof-ghostmax]
---

\subsection{A head that can attend to nothing}

Standard attention is forced to spend all of itself: softmax sums to one, so a
head must emit a full-magnitude average of its value vectors even when no key is
worth attending to. Praxis instead runs \emph{ghostmax} - the off-by-one softmax
of Miller~\cite{miller2023}, realized as a zero-valued ghost token prepended to
every key/value sequence. The ghost contributes nothing to the output but adds an
implicit $e^0 = 1$ to the denominator, so the weight on real tokens is strictly
less than one and falls toward zero when nothing matches. The head acquires an
escape valve: it may attend to nothing.

The escape valve was first proposed for \emph{precision}, not poetry: a head with
no way to say ``no match'' dumps its forced weight somewhere, producing the
activation outliers that wreck low-bit quantization. The ghost removes them, and
the same mechanism that keeps activations quantizable is the one that lets the
field stay clean.

This matters for a harmonic model specifically. A standing wave is built from
superposed components, and a head with no off switch injects a forced average
into the residual stream at every position - broadband energy the field must
then cancel. The sink lets attention go quiet where there is no signal, so the
harmonic field is shaped against silence rather than against noise the head was
obligated to emit. Dampening is not a side effect here; it is the mechanism by
which the geometry is allowed to stay clean.

\paperGhostmaxFigure
