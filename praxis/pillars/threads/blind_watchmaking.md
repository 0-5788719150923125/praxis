---
title: Blind Watchmaking
subtitle: Harmonic Latent Spaces and the Geometry of Bias and Variance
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
posture and asking was the indulgence. That reflex is not neutral. It is a
prior, learned so early in life it passes for common sense. We take up the
burden - each conjecture below names an observation that would retire it - and
ask only that the default be held to the same standard. The dominant program in
machine learning rests on one such prior: that a single architecture, given
enough parameters, data, and compute, can reach anything worth learning - that
the architecture itself is neutral ground. This leans on the Universal
Approximation Theorem, and we do not contest it. The theorem is a promise of
existence: with enough width, a network can represent the target. It is silent
on what follows - which of those representable functions finite training
actually reaches, and at what cost. Our claim lives in that silence, alongside
the theorem rather than against it: what a model learns in finite training is
set less by how large it is than by the geometry of its representation - the
shape of the space its weights are allowed to occupy. Approximation says the
destination exists; geometry says which destinations are reachable, and how
cheaply. We make that concrete with two components of the Praxis
framework~\cite{praxis2025}: a harmonic head that writes a learned standing wave
over its features, and \paperFramingAbstract In both, the classical
bias-variance tradeoff stops being a single dial. A static, population-average
rhythm (the spectrum the field phase-locks to) is pure bias; an
input-conditional modulation of that rhythm is structured variance; and we argue
the two occupy orthogonal axes of a harmonic latent space, so that they can be
lowered together rather than traded against each other - an interpretation of
the diagnostics this architecture exposes, offered with its falsifier rather
than as a theorem. This reframing motivates a central conjecture: consensus
modeling - learning the mean of a corpus - scales linearly in the patterns it
must express, while harmonic modeling, which composes patterns by interference,
scales logarithmically, because $K$ frequency components address exponentially
many configurations. That $K$ components can represent this many configurations
is proved in Section~\ref{sec:scaling}; whether training actually finds them is
not, and remains to be measured. The framework exists so that the reader can
test it.

# introduction

The dominant recipe for capability is scale. Fix a
transformer~\cite{vaswani2017attention}, then grow it: more parameters, more
tokens, more compute, with returns described by smooth scaling
laws~\cite{kaplan2020}. The recipe works, and among transformers it reports that
performance depends strongly on scale and only weakly on the model's shape - its
depth, its width, its number of heads. What it leaves untested is whether the
transformer itself sets a ceiling on which patterns gradient descent can find.
This paper takes up that question and offers a concrete alternative: that the
\textit{geometry} a model is allowed to represent, not its size, determines the
patterns accessible to it during finite training.

With geometry as defined (Section~\ref{sec:definitions}), the objects in play
are \textit{symbols} - discrete geometries the model reuses - and what it learns
is a change in symbolism over time. The oldest tradeoff in statistics gives the
first coordinate on that change. A model that minimizes error by collapsing
toward the average of its training data has high bias and low variance; a model
that chases the particulars of each example has low bias and high variance.
Classically these trade off along a single line: you choose a point on it. Our
first contribution is to argue that in a \textit{continuous, harmonic} latent
space the line can open into a plane. Read over the input distribution rather
than over resamples of the training set (Section~\ref{sec:manifold} draws the
distinction), bias and variance are carried by different parameters, and a model
may be able to move in one without paying in the other. That last step is the
claim under test, not a result.

We ground this in mechanisms that already run in Praxis, each with a diagnostic
that reads it. The harmonic head (Section~\ref{sec:manifold}) builds a
two-dimensional standing wave over (position, feature) from a learned grid of
frequency amplitudes with irrational, frozen phases. A \textit{static} amplitude
grid produces the same field for every input: it is the corpus-average rhythm,
maximum bias, a flat-by-construction prior. Making those amplitudes depend on
the input adds \textit{structured} variance - deviation that still respects the
learned harmonic constraints. \paperFramingIntro{} From these two we draw a
scaling conjecture (Section~\ref{sec:scaling}): covering $N$ patterns by their
means costs linearly in $N$; composing them by interference costs $\log N$.

This paper therefore contributes: (1) a reframing of bias and variance as
orthogonal axes of a harmonic latent space, grounded in a running implementation
and its measured diagnostics; (2) a conjecture that consensus modeling scales
linearly while harmonic modeling scales logarithmically, stated honestly as a
conjecture; (3) the Praxis framework for testing it; and (4) a candid account of
what is measured, what is conjectured, and what remains philosophy. Through
Section~\ref{sec:framework} this is a research paper; from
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
is not missing here. It is divided, and neither half can see the watch.

What makes such a lineage hard to overtake is not the quality of any one step.
Dawkins' weasel reaches its target sentence in a few dozen generations of
cumulative selection, where single-step chance would not arrive in the age of
the universe~\cite{dawkins1986}, and the same asymmetry holds outside the
program: an effort that must be right all at once is racing a process that need
only be right once per step, and never gives a step back. A ratchet does not
have to be fast. It only has to keep turning. This is one lineage, a proof of
one, and it settles nothing about rates; it is offered as the process the title
names, seen from the selector's chair.

# conclusion

We began with scale and ended with geometry. The patterns a model can learn are
set by the shape of the space its weights may occupy, and a harmonic latent
space reshapes the oldest tradeoff in the field: bias becomes a static,
population-average spectrum, variance becomes an input-conditional modulation,
and the paper's structural conjecture is that they live on orthogonal axes and
can therefore be lowered together. From that decoupling follows a conjecture
stated plainly - that covering $N$ patterns by their means costs linearly in
$N$, while composing them by interference costs $\log N$ - and a framework built
to test it rather than to argue it. And from that, in turn, follows the harder
claim: that tractability is not a fixed property of a problem but a relation
between a problem and the observer solving it. For the bounded, structured
problems real solvers face, the same instance can be costly in one
representation and nearly free in another, and changing the representation is
how it moves. Each conjecture names what would refute it. What remains is
praxis: the answer manifests through direct experimentation, and what you choose
to attend to determines what we find next.
