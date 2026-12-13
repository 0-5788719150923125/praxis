---
# Section 3.2, first half: the field equation and the reading of its static
# amplitude grid as bias. Thread prose, not run-gated: the field is the
# object the paper's argument is about, and the field_instance inline says
# which module builds it in this run, if any. The spectrum figure
# (praxis/pillars/spectrum.py) follows the paragraph it illustrates.
section: manifold
order: 20
requires:
  thread: blind_watchmaking
---

\subsection{The harmonic field: a measured instance}

The harmonic head modulates a model's hidden states multiplicatively by a
learned field $b$ - the instance this section measures, and a module a run
either builds or does not:\paperFieldInstance{}
\[
h \;\mapsto\; h \,\bigl(1 + b\bigr), \qquad
b[t,d] \;=\; \mathrm{IRFFT2}\!\left(a[f_t,f_d]\, e^{\,i\varphi[f_t,f_d]}\, /\,
f^{\alpha}\right),
\]
where $t$ indexes position, $d$ indexes feature, and $a[f_t,f_d]$ is a learnable
grid of amplitudes over a two-dimensional frequency lattice. The phases
$\varphi$ are \textit{not} learned. They are seeded by Weyl's equidistribution
theorem~\cite{weyl1916}: cell $(f_t,f_d)$ receives phase
$2\pi\,\mathrm{frac}(f_t\pi + f_d e)$, which is equidistributed on the circle
because $\pi$ and $e$ are irrational - Weyl's criterion needs only that, and no
relation between the two. A radial $1/f^{\alpha}$ envelope imposes a pink-noise
prior - which is not a free choice, and Section~\ref{sec:scaling} prices it: the
envelope attenuates exactly the high-frequency cells that interference capacity
is counted in, so the prior costs capacity unless the amplitudes are free to
grow against it. Multiplicative coupling is deliberate: the upstream network
cannot cancel the field by emitting $h(x)-b$, because the field scales features
rather than adding to them, so learning is forced to flow \textit{through} the
field rather than around it.

Now read this through the bias-variance lens.

\textbf{Bias is the static spectrum.} With a fixed amplitude grid, $b[t,d]$ is
identical for every input. It is a single rhythm imposed on all of the corpus at
once - the population average. In the limit where the grid concentrates onto one
cell, every feature oscillates to the same beat and the spectrum heatmap is
flat: maximum bias, a model that has collapsed to the mean rhythm of its data.
This is \textit{mode collapse} in the literal sense the word already carries
here - the single-mode limit of a harmonic spectrum, where the term for a
distribution's mode and the term for a frequency mode name the same event - and
it is measurable rather than diagnosed by eye. The head exposes this directly,
reporting the Hoyer sparsity of the grid (1 = a single cell, 0 = uniform)
alongside a live spectrum snapshot showing where the energy
sits.\paperHoyerConcentration{} A related reading applies where the oscillation
is carried not by a dedicated amplitude grid but by the periodic activation of a
lighter transform: the per-feature frequency spectrum of a Serpent nonlinearity
admits the same Hoyer measure. Its frequencies are learned rather than fixed on
a lattice, so it is periodic rather than harmonic in the sense of
Section~\ref{sec:definitions}, and the measure reads how concentrated its rhythm
is, not a field.\paperMtpFieldConcentration{} Early in training the heatmap is
indistinguishable from noise; under a smoothness prior it develops a clean
low-frequency band - the corpus rhythm crystallizing, with the Hoyer measure
climbing as it does.\paperSpectrumRef{}

\paperSpectrumFigure{}
