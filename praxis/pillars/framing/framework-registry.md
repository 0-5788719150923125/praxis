---
# Section 6 heading, the opening paragraph, and the list the framework-*
# bullets render into (section: framework, one \item each). The list is
# opened and closed here so it cannot render empty.
section: framework-opening
order: 10
requires:
  thread: blind_watchmaking
---

\section{The Praxis Framework}
\label{sec:framework}

Praxis~\cite{praxis2025} is a registry-based framework in which every component
- encoder, decoder, attention, optimizer, loss, router, embedding, head, memory
- is swappable, and new implementations become available through registration
without touching core infrastructure. Read in light of the preceding sections,
its components are not an arbitrary catalogue; each one shapes the
representational geometry in a different way, and the framework's purpose is to
let those geometries be combined and compared rather than to scale any one of
them.

\begin{itemize}[noitemsep]
\paperFramingFramework
\end{itemize}
