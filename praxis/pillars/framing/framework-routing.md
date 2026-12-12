---
# Section 6 bullet: routing and tools. Framework-wide (praxis/routers, registry
# "routers"), so no requires. Formerly a static bullet in body.tex.
section: framework
order: 50
---

\item \textbf{Routing}: mixture-of-experts~\cite{shazeer2017outrageously},
Mixture-of-Depths~\cite{raposo2024mod}, which lets each layer skip the tokens
it is not needed for, and SMEAR~\cite{muqeeth2024smear}, which merges experts
in parameter space rather than choosing among them. With \textbf{tool
integration}, they let several geometries coexist and let external, bias-free
computation enter the loop.
