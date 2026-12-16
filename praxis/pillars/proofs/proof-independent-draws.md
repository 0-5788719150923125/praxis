---
# Backs unnoticed-discarded: the exact floor on the loss of a model that draws
# dependent codes independently (their total correlation).
kind: proposition
supports: [unnoticed-discarded]
---

# statement

Let the codes $X_1, \dots, X_n$ have joint distribution $p$, given everything
the model sees. If the model draws them independently, from $q = q_1 \cdots
q_n$, then \[ \mathrm{KL}(p \,\|\, q) \;\ge\; \sum_{i} H(X_i) - H(X_1, \dots,
X_n), \] with equality when each $q_i$ is the true distribution of $X_i$. The
right side is zero only if the codes are independent.

# proof

Write $p_i$ for the distribution of $X_i$ under $p$. Splitting the logarithm
gives $\mathrm{KL}(p\,\|\,q) = \mathrm{KL}(p\,\|\,p_1\cdots p_n) + \sum_i
\mathrm{KL}(p_i\,\|\,q_i)$. The last sum is nonnegative and vanishes when every
$q_i = p_i$. The first term equals $\sum_i H(X_i) - H(X_1,\dots,X_n)$, does not
involve $q$, and is zero only when $p = p_1 \cdots p_n$.
