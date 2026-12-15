---
# Section 6: the opening paragraph, and the list that holds the bullets tagged
# components (one \item each). The list is opened and closed here so it cannot
# render empty.
---

Praxis~\cite{praxis2025} is a registry-based framework in which every component
- encoder, decoder, attention, optimizer, loss, router, embedding, head, memory
- is swappable, and new implementations become available through registration
without touching core infrastructure. Read in light of the preceding sections,
each of its components shapes the representational geometry in a different way,
and the framework's purpose is to let those geometries be combined and compared.

\begin{itemize}[noitemsep]
\paperPull{components}
\end{itemize}
