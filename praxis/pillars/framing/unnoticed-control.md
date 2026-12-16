---
# The fourth way: a random substitute does as well. Ledger entries crossing and
# crossing-text.
---

One of our ideas worked. A looped model was made to destroy any activation that
met its own past, the way a path cancels where it crosses itself. On a toy task
it solved strings eight times the length it was trained on with 25 of 36 random
seeds, where a plain loop managed 6.

Then we added the control. Destroying activations at random solved 22. The
crossing, the geometry and the reason for it were worth three seeds in 36, which
is no more than luck can supply. On real text the plain loop beat both, and the
crossing took eight times as long.

This was known. Destroying activations at random is a form of dropout, which has
been in print since 2014~\cite{srivastava2014dropout}. We had reinvented it with
a diagram.
