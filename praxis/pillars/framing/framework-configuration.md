---
# Section 6, closing paragraph, after the generated account of how the run
# was trained: the configuration hierarchy, the run history, and the
# benchmark comparison the paper still owes.
section: framework-closing
order: 10
requires:
  thread: blind_watchmaking
---

The configuration hierarchy (Environments $>$ CLI $>$ Experiments $>$ Defaults)
makes arbitrary combinations reproducible: different attention per expert,
optimizers per layer, frequency offsets~\cite{time2vec2019,tancik2020} per head.
\paperRunsLogged{} training runs are documented in the run history. This paper
does not yet present a benchmark table. The framework is the instrument, and the
comparison the scaling conjecture needs - one budget, with and without the
harmonic field - is owed by the author; inviting the reader to run it does not
replace it.
