---
# Enables when the run builds the harmonic latent space - a harmonic/crystal
# head or the CALM codec (uses_harmonic_latent, OR'd in framing.py).
section: framework
order: 30
requires:
  uses_harmonic_latent: [true]
---

\item \textbf{Harmonic and crystal heads}, together with the encoders that
build a latent in the same basis, supply the harmonic latent space of
Sections~\ref{sec:manifold}-\ref{sec:harmonic}; a
test-time neural memory and a contrastive-isotropy objective~\cite{simctg2022}
address long-range coherence by shaping the representation rather than by
enlarging the model.
