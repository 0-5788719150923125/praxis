---
# Opens the account of how the run was trained as part of the argument that
# architecture is not neutral ground. The account itself is generated
# (praxis/pillars/optimization.py).
---

\subsection{How the model is trained}

A paper that argues architecture is not neutral ground owes the reader the same
disclosure about its optimizer, because an update rule is a choice of geometry
too. Steepest descent is only defined relative to a norm, and which norm a rule
descends under decides which directions in weight space are cheap. The framework
therefore registers optimizers the way it registers heads and attention - as
swappable geometry - and this section reports the ones the present run selected.

\paperOptimizationAccount
