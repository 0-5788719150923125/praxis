---
# Serpent (praxis/activations/serpent.py), the periodic activation of the
# byte-latent-g lineage. Not reported anywhere in the paper before; the only
# Serpent prose was the MTP bank's.
tags: [activation]
requires:
  activations: [serpent]
---
\ifpaperHarmonicThesis The oscillation is not confined to an output head or a
codec. \fi The feedforward nonlinearity in this run is Serpent, an extension of
Snake~\cite{ziyin2020snake}: \(y = x + \sin^2(\alpha x)\,\alpha/(\alpha^2 +
\varepsilon^2) + \gamma \sin(\beta x)\), with \(\alpha\), \(\beta\) and
\(\gamma\) learned per feature. Snake's argument is that ReLU, tanh and sigmoid
networks cannot extrapolate periodic structure, and that a monotone \(x\) plus a
squared sine supplies the periodic bias without giving up ReLU's ease of
optimization. Serpent adds a second sine with its own frequency and amplitude,
and replaces Snake's \(1/\alpha\) with a smooth rectification bounded at
\(1/\varepsilon\), so a feature whose frequency drifts toward zero cannot blow
up. Every feature of the trunk carries frequencies of its own, fit by gradient
descent rather than fixed on a lattice.