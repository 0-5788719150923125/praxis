---
# The library-of-Babel reading of the outer representation, and the
# continuous-series genre it implies. Moved out of body.tex 2026-12-07: both
# paragraphs are claims about a reconstructing codec's patch latent (the
# frozen phases and fixed lattice as alphabet and page, reconstruction and
# prediction as neighboring pages, "the codec's continuous latent"), which only
# the CALM codec builds.
section: library
order: 10
requires:
  codec_mode: [calm]
---

This has a precise literary shape. A fixed alphabet and a fixed page length
already contain every text that could be written - Borges' Library of Babel,
whose modern realization stores nothing and instead returns any page from a
reversible address-to-content function~\cite{libraryofbabel}. The harmonic
patch is such a library: the frozen phases and the fixed lattice fix the
alphabet and the page, and the amplitudes are the address. Reconstructing
the consumed patch and predicting the next are then not searches through
that space but its two neighboring pages, read off by the same invertible
transform - the linear solve that carries the field between coefficients and
content, worked at the edges of a fixed-length window rather than its
interior.

Carry that reading forward and the genre of the problem shifts. If a patch
is an address into a fixed continuous space, then underneath the tokens the
interior is \textit{time-series modeling over continuous samples} -
statistical fitting of a real-valued signal against a fixed basis, the
discrete vocabulary only a boundary condition imposed at the edges and the
interior continuous throughout. The codec's continuous latent is the native
object and the tokens the incidental one; the architecture's
already-validated instances are literally continuous series, not text.
