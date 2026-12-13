---
# Section 3.2, closing: weight decay as the canonical single dial, and why
# the geometry-bearing matrices largely go without it. Marked in the text as
# a departure with its falsifier; the decay a run actually used is reported
# by praxis/pillars/optimization.py in Section 6.
section: manifold
order: 30
requires:
  thread: blind_watchmaking
---

One consequence is a stance on weight decay we state as a deliberate departure
rather than a settled result. Weight decay is the canonical \textit{single}
complexity dial - a uniform shrink toward zero applied across every parameter at
once - and its usual justification is the overparameterized regime, where
capacity is abundant and pulling weights flat is how one buys a simpler, flatter
solution. But a uniform shrink is precisely the one-knob instrument this section
has been arguing against: it does not distinguish the static spectrum that
carries the corpus rhythm from the input-conditional deviation on top, so it
presses on bias and variance together, the coupling we built targeted controls
(the smoothness prior, the bounded delta) to avoid. In the underparameterized
regime the objection sharpens, because there the learned geometry is not surplus
capacity to be regularized away but the signal itself - the standing spectrum
\textit{is} the model - and a persistent pull toward zero, however slow, erodes
exactly the structure the architecture exists to accumulate. Where the
architecture supplies its own norm control, we therefore largely eliminate
weight decay on the geometry-bearing matrices rather than tune it: with an
orthogonalized interior update (a bounded step), RMS-normalized harmonic latents
and fixed harmonic bases, the growth that weight decay ordinarily guards against
is already bounded by construction. Not every run is configured that way; the
training paragraphs of Section~\ref{sec:framework} report the decay the current
run actually used. This is a hot take, and we mark its falsifier plainly: the
claim fails if the geometry-bearing weight norms grow without bound once the
decay is removed, at which point a whisper of decay - not the conventional
amount - is the correct repair. What the argument does \textit{not} touch is the
targeted controls themselves; the bounded envelope that holds variance in check
is a control on one axis, not a global dial, and it stays. The harmonic field's
own amplitude grid is the plainest case: it is exempt from decay outright, since
its size is the size of the signal it encodes.
