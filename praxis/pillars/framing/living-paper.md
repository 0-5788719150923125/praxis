---
# The document system, and how the ledger grows. Counts come from
# praxis/pillars/census.py.
---

\subsection{A paper that can be wrong again}

This document was built for one run. Its source is an outline and a library of
\paperCensusFragments{} prose fragments stored beside the code. The outline
decides what goes where. A fragment says what it requires of a run, and one
whose requirements are not met is left out along with its citations.
\paperCensusGated{} are gated on the run's configuration, and
\paperCensusRendered{} render here. Generating a document from the computation
it reports is an old
practice~\cite{knuth1984literate,leisch2002sweave,xie2014knitr}, and we claim no
priority for doing it.

The gates kept the original paper from describing a mechanism its run did not
build. They could not keep it from arguing for one. A test can check that a
sentence about a harmonic head appears only when there is a harmonic head, and
no test we wrote asked whether the sentence was true.

The ledger is kept the same way. A failure is a file, and adding one puts a
numbered entry in Appendix~\ref{sec:ledger} and changes the count in the
introduction, with no other edit.
