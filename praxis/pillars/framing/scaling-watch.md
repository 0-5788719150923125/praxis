---
# Section 5 heading and 5.1, "The watch": the title's metaphor held
# literally. Gears that turn in unison against gears turned in sequence; the
# frozen phases as the teeth, the amplitude grid as the mainspring. The
# run's own loop (recurrent-watch, halting-*) extends it by order.
section: scaling
order: 10
requires:
  thread: blind_watchmaking
---

\section{The Scaling Conjecture}
\label{sec:scaling}

\subsection{The watch}

Hold the title literally for a moment. A watch is a mechanism of intricate,
meshed gears, and what makes it a watch is that the gears turn \textit{in
unison}. Drive one and you drive them all, because the teeth couple them into a
single body. Now try to run the watch by turning each gear in sequence - one at
a time, the rest held still. You cannot. The logic does not merely become
inefficient; it stops being a watch. The architecture, the mesh itself, forbids
sequential operation. The coupling is the whole point.

Autoregressive consensus modeling is the attempt to turn the gears in sequence.
It emits one position, conditions on it to emit the next, and accumulates the
answer a tooth at a time. For a coupled system this is the wrong shape of
computation, and its cost is the cost of enumeration: linear in the parts.

The harmonic field turns the gears in unison. The frozen Weyl phases are the
teeth - the coupling, cut once and never re-cut, that ties every feature to
every position in fixed relation. The amplitude grid is the single mainspring.
One inverse transform releases it, and the entire field, every $(t,d)$ cell at
once, assumes its shape in a single coupled motion rather than a loop over
positions. That is the mechanical content of ``logarithmic'': the whole
mechanism moves together, so the cost tracks the number of independent rhythms
it carries, not the number of positions it must cover.

And the field is \textit{rebuilt}, not advanced. With input-conditional
amplitudes it is re-derived from the input rather than carried forward and
nudged; in the limit, the entire shape is reconstructed at every decision
boundary, all of them, the whole computation re-formed around the present input.
What the model learns under the smoothness prior - which asks the field at one
position to predict the field at the next - is not a sequence of outputs but
\textit{the ability to hold a shape over time}: to keep the gears meshed, to
keep the watch a watch, while the hands sweep. The frozen phases protect the
coupling; the smoothness prior protects the form.

This is why the geometric framing is not ornament. Nearly anything we can
imagine can be written as a shape - a configuration in some space, a standing
wave, a mesh of constraints that must move together or not at all. A model that
builds shapes and protects them over time models that structure directly, in
unison, where a model that enumerates is forever turning one gear and hoping the
rest follow. There is something here, and the rest of this section is an attempt
to say how much.
