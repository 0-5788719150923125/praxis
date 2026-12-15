---
# Run survival and the idea list (praxis/pillars/attrition.py) around the
# failures (praxis/pillars/failures).
---

\subsection{How long things last}

Training a model here means starting a run and watching it.
\paperSurvivalEarly{} of the \paperSurvivalRuns{} runs on this machine ended
before step 1,000 (Figure~\ref{fig:survival}). Runs started only to check that
the code worked are left out.

\paperSurvivalFigure

\subsection{What ran and lost}

\paperFailureCount{} entries, oldest first. Each gives what we assumed, what
happened, and what it rules out. The last line is the useful one: it is the only
part of a failure that transfers to somebody else. Bits are per character or per
byte as marked, and lower is better.

\paperFailures

\clearpage \subsection{What was only written down}

These are the titles of all \paperIdeaCount{} idea notes in the repository.
Being on this list means that it was written down, usually because it looked,
that day, like the one.

\paperIdeas
