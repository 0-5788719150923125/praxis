---
# Section 6 category bullet: input representation. Always present; lists every
# supported family and ends with the run's own, from the run-representation
# bank (exactly one of those fragments fires).
section: framework
order: 10
requires:
  thread: blind_watchmaking
---

\item \textbf{Input representations}: subword tokens; bytes through
ByteLatent's entropy-based patching~\cite{pagnoni2024byte}; bytes through the
Abstractinator, which writes each patch as a stack of residual codes; or a CALM
codec~\cite{calm2025}, which compresses each patch into one continuous vector.
Each decides which correlations survive before the trunk sees anything.
\paperFramingRunRepresentation
