---
# Section 6, directly after the generated account of how the run was trained
# (praxis/pillars/optimization.py), which reports the decay the run used: weight
# decay as the canonical single dial, and why the geometry-bearing matrices
# largely go without it. Stated as a departure, with its falsifier.
section: framework-closing
order: 5
requires:
  thread: blind_watchmaking
---

One stance on weight decay follows from Section~\ref{sec:manifold}, and we state
it as a deliberate departure rather than a settled result. Weight decay is the
canonical \textit{single} complexity dial - a uniform shrink toward zero across
every parameter, justified where capacity is abundant and a flatter solution is
the goal. It cannot tell the static spectrum from the input-conditional
deviation on top, so it presses on bias and variance together. In the
underparameterized regime the objection sharpens: there the learned geometry is
not surplus capacity to be regularized away but the signal itself, and a
persistent pull toward zero erodes the structure the architecture exists to
accumulate. Where the architecture supplies its own norm control - an
orthogonalized interior update, RMS-normalized harmonic latents, fixed harmonic
bases - we therefore largely remove decay from the geometry-bearing matrices
rather than tune it, and the harmonic field's amplitude grid is exempt outright,
since its size is the size of the signal it encodes. Not every run is configured
that way, and this section reports the decay the current run actually used. The
falsifier: if the geometry-bearing weight norms grow without bound once decay is
removed, a whisper of decay - not the conventional amount - is the correct
repair. The targeted controls, the smoothness prior and the bounded envelope,
each act on one axis and stay.
