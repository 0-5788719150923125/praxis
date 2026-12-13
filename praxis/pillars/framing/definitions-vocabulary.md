---
# Section 2: the heading and the terms every build of this thread defines
# (harmonic, amplitude/frequency/phase/velocity, frozen phases, geometry,
# symbol, bias and variance, Koopman). The mechanism terms follow as their
# own fragments, each gated on the run building the mechanism.
section: definitions
order: 1
requires:
  thread: blind_watchmaking
---

\section{Definitions}
\label{sec:definitions}

The paper leans on a small vocabulary, used precisely. It is ordinary signal
processing; the only commitment is to read the model's representations through
it.

\textbf{Harmonic.} A representation is \textit{harmonic} when it is carried by a
superposition of oscillatory modes over a fixed frequency basis - amplitudes and
phases on a frequency lattice, inverse-transformed into the signal - rather than
by values in the raw signal space. The field $b =
\mathrm{IRFFT}(a\,e^{i\varphi}/f^{\alpha})$ of Section~\ref{sec:manifold} is the
concrete instance: $a$ is a spectrum of amplitudes, $\varphi$ a set of phases,
$f$ the frequency lattice. The word is not shorthand for ``oscillating'' or
``smooth''; it is the literal claim that the representation is a sum of fixed
modes and that only their amplitudes vary.

\textbf{Amplitude, frequency, phase, velocity.} A mode at frequency $f$
contributes $a_f\cos(2\pi f x + \varphi_f)$: \textit{amplitude} $a_f$ is how
much of the mode is present, \textit{phase} $\varphi_f$ is where in its cycle it
sits, \textit{frequency} $f$ is which mode it is. A mode's frequency is also its
angular \textit{velocity} - the rate its phase advances - so for a single mode
``frequency'' and ``velocity'' name the same quantity, and a velocity that
varies across the signal is simply a frequency that changes (a chirp). In the
harmonic head of Section~\ref{sec:manifold} the amplitudes are learned, the
frequencies are a fixed lattice, and the phases are \textit{frozen}.

\textbf{Frozen phases.} The phases are seeded once - by Weyl equidistribution
(Section~\ref{sec:manifold}) - and never trained. This is what fixes the basis:
the same modes describe every input, and learning moves only the amplitudes. A
representation whose phases are learned per input has no fixed basis and is not
harmonic in our sense.

\textbf{Geometry.} The superposition of modes at one moment is a point - a
\textit{geometry} - in the latent space; inputs that share an amplitude
configuration form a cluster of such points (the crystal-head centers,
Figure~\ref{fig:geometry}). ``Overlaid geometries'' are several modes present at
once. Distinct modes are orthogonal (the spectral theorem), so independent
quantities can occupy separate modes without interacting - the property
Section~\ref{sec:manifold} uses to pull bias and variance apart.

\textbf{Symbol.} A \textit{symbol} is a discrete, reusable geometry - a
configuration the model commits to and recombines, not a one-off point. The
crystal-head centers (Figure~\ref{fig:geometry}) are symbols in this sense: a
finite, sparsely populated set of geometric units that recur across inputs. A
symbol can be a geometry, but not every geometry is a symbol - the added content
is that it is discrete and reused. We mean this in the literal, measurable sense
(a clustered, low-dimensional set of recurring configurations), not the semiotic
one. Read across training, this set is what grokking discovers - the periodic
algorithm a network recovers only after its delayed memorize-then-generalize
transition~\cite{nanda2023grokking,power2022grokking}; a model with frozen
phases is handed that basis at init, so it begins \textit{post-grok} rather than
working toward the transition. Reading computation as a \textit{change in
symbolism over time} - which symbol is active, and how it shifts across position
and depth - is the temporal companion to the static picture above: the symbol
set is fixed, and what moves is which symbol is active, re-fitted per input (the
\textit{always grokking} conjecture, collected with the others in the
Discussion).

\textbf{Bias and variance, in these terms.} \textit{Bias} is the time-invariant
part of the spectrum, the amplitudes shared across all inputs (the corpus
rhythm); \textit{variance} is the input-conditional deviation on top, carried by
different spectral components and different parameters. Both are decompositions
of the model's function over the \textit{input} distribution - what stays fixed
across inputs, and what moves with them - and not over resamples of the training
set, which is the axis the classical decomposition's variance term measures. Two
distinct quantities share the name; this paper means the first one throughout,
and Section~\ref{sec:manifold} says why that is the one an architecture can put
coordinates on. The two do not stop being a spectrum: at any single decision
boundary, a neuron's value still sets a \textit{ratio} - how much corpus rhythm
and how much input-conditional deviation pass downstream - a point between the
ends. What the harmonic latent removes is the assumption that \textit{one} such
ratio stands for the whole model. There are many - a consensus of independent
decision boundaries, each free to sit at its own point - and it is the aggregate
of those ratios, not any single one, that lets bias and variance move as
orthogonal coordinates rather than the two ends of a single dial.

\textbf{Harmonics over time (Koopman).} When the representation \textit{evolves}
- across sequence position, or across recurrent-depth steps - the harmonic claim
is that it evolves approximately \textit{linearly in the mode basis}: each mode
carries its own frequency forward and the nonlinear dynamics become a linear
operator on the spectrum. This is the Koopman view~\cite{koopman1931} of a
dynamical system, and the sense in which we say the model works ``in harmonic
space.'' The claim has a boundary, and is therefore falsifiable: a
representation whose basis depends on the input, that is not a superposition of
a fixed set of modes, or whose dynamics are not approximately linear in any
fixed basis, is \textit{not} harmonic here. The universality - that \textit{any}
dynamics admits such a description - holds only in an infinite-dimensional
limit; the working claim is that a \textit{finite} harmonic basis approximates
this model's behavior well enough to measure, and how well is an empirical
question, not a definition.
