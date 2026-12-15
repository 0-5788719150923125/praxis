---
# The registry, and the census table (praxis/pillars/census.py).
---

\subsection{One registry}

Every interchangeable part of Praxis~\cite{praxis2025} is declared in a
namespace of one registry: \texttt{attention}, \texttt{activations},
\texttt{encoders}, \texttt{optimizers}, and so on through
\paperCensusNamespaces{} of them (Table~\ref{tab:census}). An entry is a named
profile with a one-paragraph description of what it does, and
\paperCensusFlags{} launch flags choose among them. Adding a mechanism is one
registry entry. From that entry alone it becomes a value its flag accepts, a row
in the option reference, a choice listed in every annotated configuration file,
and something a passage of this paper can require of a run.

The idea is not ours. fairseq~\cite{ott2019fairseq} and
Tensor2Tensor~\cite{vaswani2018tensor2tensor} register architectures and
optimizers and select them by flag, AllenNLP~\cite{gardner2018allennlp}
assembles registered components from a configuration file, and
x-transformers~\cite{wang2020xtransformers} gathers dozens of published
variations as options of one transformer.

\begin{table}[H] \centering \footnotesize \paperCensusTable \caption{Every
registry namespace and the number of profiles in it, counted at build time. A
profile here is implemented. Very few have been shown to help.}
\label{tab:census} \end{table}
