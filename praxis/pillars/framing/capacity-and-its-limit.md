---
# The capacity proposition, with what it does not show.
proofs: [proof-interference-capacity]
---

\subsection{The proof}

One piece of mathematics in the original paper holds. Add together $K$ waves of
different frequencies, each with its own amplitude, and the number of distinct
patterns you can make grows exponentially in $K$. No single wave carries the
pattern. It lives in where they reinforce and where they cancel, which is to say
that the interference is the signal.

The proof does not help us, and the reason takes one sentence: it uses nothing
about waves except that they are orthogonal. Any orthonormal basis gives the
same count, so a harmonic model has no more room than any other model that
spreads its patterns across its units~\cite{bengio2013}. We proved that the
capacity exists. The paper needed training to reach it, and a proof about what
can be represented is silent about that.

Part \emph{(i)} has a consequence we had not noticed until we needed it. The
total energy of the field is $\tfrac{n}{2}\sum_k c_k^2$, whatever the phases
are. Phases decide where the waves cancel. They cannot change how much is there.
