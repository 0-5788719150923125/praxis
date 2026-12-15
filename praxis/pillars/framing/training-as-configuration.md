---
# Opens the account of how the run was trained plainly. The account itself is
# generated (praxis/pillars/optimization.py).
---

\subsection{How the model is trained}

An update rule is part of a run's configuration in the same way its attention
and its head are. Steepest descent is only defined relative to a norm, and which
norm a rule descends under decides which directions in weight space are cheap.
The framework registers optimizers as profiles, and this section reports the
ones the present run selected.

\paperOptimizationAccount
