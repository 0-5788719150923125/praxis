---
title: Blind Watchmaking
subtitle: Harmonic Latent Spaces and the Geometry of Bias and Variance
argues: [harmonic-thesis]
outline:
  - title: Introduction
    pull: [introduction]
  - title: Definitions
    label: definitions
    pull:
      - definitions-vocabulary
      - definitions-ghostmax
      - definitions-dropoff
      - definitions-carriers
  - title: The Mean and the Manifold
    label: manifold
    pull:
      - manifold-tradeoff
      - manifold-field
      - manifold-field-concentration
      - manifold-delta
      - manifold-delta-basis
      - manifold-separate-parameters
      - manifold-temperature
      - manifold-figure-temperature
      - manifold-temperature-calm
      - manifold-temperature-halo
      - manifold-which-variance
  - title: Harmonic Latent Space
    label: harmonic
    pull:
      - harmonic-codec
      - mtp-draft
      - mtp-mechanism
      - mtp-draft-window
      - geometry-looks-like-nature
      - activation
      - attention
      - halo-energy-ring
      - kaleidoscope-attention
      - kaleidoscope-coords
      - kaleidoscope-selection
      - the-seed-dissolves
      - harmonic-titans-memory
      - memory-depth-bank
      - memory-dual-regime
      # The outer representation.
      - outer-pressure
      - outer-objectives
      - library-calm
      - extrapolation-claim
      - extrapolation-mtp
      - extrapolation-serpent-rnn
      - rim-sinks-both
      - rim-sinks-head
      - rim-masks-figure
      - rim-information-density
      - rim-density-measurement
      - flip
      - outer-coupled-in-time
      - outer-event-driven
      - outer-seam
  - title: The Scaling Conjecture
    label: scaling
    pull:
      - scaling-watch
      - interference-conjecture
      - interference-capacity
      - turning-gears
      - recurrent-watch
      - loop
      - prismatic-watch
      - capacity-compute
      - ghost-input-axis
      - halting-trinary
      - halting-log-prior
      - halting-reinject
      - abundance-frontier
      - edge-float-nonlinearity
  - title: The Praxis Framework
    label: framework
    pull:
      - framework-registry
      - training-as-geometry
      - framework-weight-decay
      - framework-configuration
  - title: Attention as a Constructor
    label: constructor
    pull:
      - constructor-register
      - prismatic-constructor
      - constructor-observer-effect
  - title: Discussion
    pull:
      - observers-opening-question
      - observers-tractability
      - coupling-felt-observer
      - entrainment-reconciliation
      - entrainment-open-system
      - temperament-structure
      - watchmaking-literal
      - watchmaker
      - watchmaking-tempo
      - watchmaking-practitioner
      - architecture-separation
      - computation-direction
      - self-evolution
      - standing-conjectures
      - limitations
      - conclusion-ascent
  - title: Conclusion
    pull: [conclusion]
appendix: [current-experiment]
pillars:
  - runs
  - datasets
  - framing
  - geometries
  - spectrum
  - strands
  - evolution
  - halting
  - ghostmax
  - inlines
  - optimization
  - conjectures
  - proofs
---

# abstract

Do you exist in other people's realities the same way you exist in your own? It
is a question the field tends to defer: the reflex is to hand the burden of
proof back to whoever raised it, as if demanding evidence were the neutral
posture and asking was the indulgence. That reflex is a prior, learned so early
in life it passes for common sense. We take up the burden - each conjecture
below names an observation that would retire it - and ask only that the default
be held to the same standard. The dominant program in machine learning rests on
one such prior: that a single architecture, given enough parameters, data, and
compute, can reach anything worth learning - that the architecture itself is
neutral ground. This leans on the Universal Approximation Theorem, and we do not
contest it. The theorem is a promise of existence: with enough width, a network
can represent the target. It is silent on what follows - which of those
representable functions finite training actually reaches, and at what cost. Our
claim lives in that silence: what a model learns in finite training is set by
the geometry of its representation - the shape of the space its weights are
allowed to occupy. Approximation says the destination exists; geometry says
which destinations are reachable, and how cheaply. We make that concrete with
two components of the Praxis framework~\cite{praxis2025}: a harmonic head that
writes a learned standing wave over its features, and \paperPull{abstract-codec}
In both, the classical bias-variance tradeoff stops being a single dial. A
static, population-average rhythm (the spectrum the field phase-locks to) is
pure bias; an input-conditional modulation of that rhythm is structured
variance; and we conjecture that the two occupy orthogonal axes of a harmonic
latent space, so that they can be lowered together rather than traded against
each other. This motivates a second conjecture, about cost: covering patterns
one mean at a time scales linearly in the patterns to be expressed, while
composing them by interference scales logarithmically, because $K$ frequency
components address exponentially many configurations. That count is proved in
Section~\ref{sec:scaling}; whether a fixed harmonic basis lets training reach
those configurations where a learned basis does not is the open question, and
remains to be measured. The framework exists so that the reader can test it.

# introduction

The dominant recipe for capability is scale. Fix a
transformer~\cite{vaswani2017attention}, then grow it: more parameters, more
tokens, more compute, with returns described by smooth scaling
laws~\cite{kaplan2020}. The recipe works, and among transformers it reports that
performance depends strongly on scale and only weakly on the model's shape - its
depth, its width, its number of heads. What it leaves untested is whether the
transformer itself sets a ceiling on which patterns gradient descent can find.
That a representation shapes what training reaches is established in general:
some functions cost exponentially more units at small
depth~\cite{telgarsky2016}, a Fourier feature map changes which frequencies a
network learns~\cite{tancik2020}, and networks that grok modular arithmetic do
it by finding a Fourier solution~\cite{nanda2023grokking}. This paper proposes
one specific case: that a fixed harmonic \textit{geometry}, alongside size,
decides which patterns are cheap for a model to reach in finite training.

With geometry as defined (Section~\ref{sec:definitions}), the objects in play
are \textit{symbols} - discrete geometries the model reuses - and what it learns
is a change in symbolism over time. The oldest tradeoff in statistics gives the
first coordinate on that change. A model that minimizes error by collapsing
toward the average of its training data has high bias and low variance; a model
that chases the particulars of each example has low bias and high variance.
Classically these trade off along a single line: you choose a point on it. Our
first contribution is to argue that in a \textit{continuous, harmonic} latent
space the line can open into a plane. The static part of the field, the same for
every input, carries the bias; the input-conditional part carries the variance
(Section~\ref{sec:manifold} ties both to their classical definitions); and
because the two are carried by different parameters, a model may be able to move
in one without paying in the other. That last step is the claim under test.

We ground this in mechanisms that already run in Praxis, each with a diagnostic
that reads it. The harmonic head (Section~\ref{sec:manifold}) builds a
two-dimensional standing wave over (position, feature) from a learned grid of
frequency amplitudes with irrational, frozen phases. A \textit{static} amplitude
grid produces the same field for every input: it is the corpus-average rhythm,
maximum bias, a flat-by-construction prior. Making those amplitudes depend on
the input adds \textit{structured} variance - deviation that still respects the
learned harmonic constraints. \paperPull{intro-codec} From these two we draw a
scaling conjecture (Section~\ref{sec:scaling}): a code with one unit per pattern
costs linearly in $N$ patterns, a code that composes them by interference costs
$\log N$, and a fixed harmonic basis moves a model toward the second.

This paper therefore contributes: (1) a reframing of bias and variance as
orthogonal axes of a harmonic latent space, grounded in a running implementation
and its measured diagnostics; (2) a conjecture that a fixed harmonic basis moves
a model from linear toward logarithmic cost in the patterns it covers, stated
honestly as a conjecture; (3) the Praxis framework for testing it; and (4) a
candid account of what is measured, what is conjectured, and what remains
philosophy. Through Section~\ref{sec:framework} this is a research paper; from
Section~\ref{sec:constructor} on, the same lens is turned on observers, as
argument and conjecture, marked as such.

# watchmaker

A sibling of this framework makes the borrowing more literal still. Ghost
Notes~\cite{ghostnotes2026}, a spectral visualizer, has been grown entirely
this way: its author has not written a line of its code, nor read one. The loop
is the biomorph program's. Dawkins chose among a screen of mutated offspring by
eye and never touched the genes that grew them; here a language model edits the
code, the author watches what the running program does, reports what broke or
fell short, guesses at what the model is getting wrong underneath, and keeps
whatever survives. More than three hundred retained changes later, the lineage
carries more than a dozen downstream projects and dozens of published videos,
and no one has ever held its design whole.

The blindness is real, but it is not the kind Dawkins described, and the
difference is worth stating. Neither party lacks foresight - each edit is an
attempt, each report a hypothesis. What each lacks is the other's view: the
author sees only the phenotype, the model sees the genotype and only a
description of the phenotype, and no single vantage holds both. The watchmaker
here is divided, and neither half can see the watch.

What makes such a lineage hard to overtake is that its steps accumulate.
Dawkins' weasel reaches its target sentence in a few dozen generations of
cumulative selection, where single-step chance would not arrive in the age of
the universe~\cite{dawkins1986}, and the same asymmetry holds outside the
program: an effort that must be right all at once is racing a process that need
only be right once per step, and never gives a step back. A ratchet only has to
keep turning. This is one lineage, a proof of one, and it settles nothing about
rates; it is offered as the process the title names, seen from the selector's
chair.

# conclusion

We began with scale and ended with geometry. The patterns a model reaches in
finite training are set by the shape of the space its weights may occupy, and a
harmonic latent space reshapes the oldest tradeoff in the field: bias is carried
by a static, population-average spectrum, variance by an input-conditional
modulation, and the paper's structural conjecture is that they live on
orthogonal axes and can therefore be lowered together. Beside it stands a
conjecture about cost - that a code with one unit per pattern grows linearly in
$N$ patterns, a code that composes them by interference grows as $\log N$, and a
fixed harmonic basis moves a model toward the second - and a framework built to
test it. And from that, in turn, follows the harder claim: that tractability is
a relation between a problem and the observer solving it. For the bounded,
structured problems real solvers face, the same instance can be costly in one
representation and nearly free in another, and changing the representation is
how it moves. The question we opened with stays open; this is the part of it we
know how to measure. Each conjecture names what would refute it. What remains is
praxis: the answer manifests through direct experimentation, and what you choose
to attend to determines what we find next.
