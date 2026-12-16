---
# Backs unnoticed-basis: which complete orthonormal basis a model reads through
# cannot matter under a rotation-equivariant optimizer. The symmetry is the one
# in Ng (2004) and Li, Zhang and Arora (2021), extended here to Muon's step.
kind: proposition
supports: [unnoticed-basis]
---

# statement

Let a model read its input through $V = WQ$, where $W \in \mathbb{R}^{m \times
n}$ is trained, the rows of $Q \in \mathbb{R}^{n \times n}$ are a fixed
orthonormal basis, and the rest of the model, with parameters $\phi$, sees $W$
only through $V$. Let $W$ be trained by gradient descent, with or without
momentum, weight decay, averaging of the iterates, or Muon's orthogonalization
of the step, from a start $W_0$ whose distribution is unchanged by rotation, as
independent Gaussian entries are. Then the distribution of the trained model
does not depend on $Q$.

# proof

By the chain rule $\nabla_W L = (\nabla_V L)\,Q^{\top}$. Multiply each update of
$W$ on the right by $Q$ and use $Q^{\top} Q = I$. A gradient step becomes $V
\leftarrow V - \eta\,\nabla_V L$. Momentum, weight decay and averaging are
linear in $W$ and its gradients, so they carry over unchanged. Muon replaces a
momentum matrix $M$ by a sum of terms $M (M^{\top} M)^k$, after scaling by a
norm that rotation preserves, and \[ (M Q^{\top})\bigl((M Q^{\top})^{\top} M
Q^{\top}\bigr)^k \;=\; M (M^{\top} M)^k\, Q^{\top}, \] so the factor $Q^{\top}$
passes through that step as well. The updates of $V$ and $\phi$ therefore never
mention $Q$. The start $V_0 = W_0 Q$ has the distribution of $W_0$ by
assumption. The same recursion from the same start gives the same distribution
at the end.
