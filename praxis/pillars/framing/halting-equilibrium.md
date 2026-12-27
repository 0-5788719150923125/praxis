---
# The recurrent loop solved to a fixed point (praxis/halting/equilibrium.py,
# --halting-type equilibrium; byte-latent-m). Stands in for recurrent-watch,
# which folds_depth turns off: that fragment describes a loop re-formed under a
# per-depth modulation, and this loop runs one function at every turn. Also
# states how the solve reads the information-density conjecture, including the
# causal confound that makes the depth version of it weak, and splices the
# measured neighbor and warm-start readings in through paperEquilibriumReading.
tags: [loop]
order: 10
requires:
  halting_type: [equilibrium, equilibrium_confirmed, equilibrium_sloped]
  recurrent_steps: [">1"]
---
\ifpaperHarmonicThesis The gear can also be turned until it stops. \fi In this
run the recurrent loop is not unrolled for a set number of turns; it is solved.
The same weights are applied again and again until the state no longer moves -
until the relative change of the whole state between successive turns falls
\paperSolveTolerance{}, or a budget of \paperRecurrentSteps{} turns runs out - and
the answer is defined as the place the loop stops: the fixed point \(z^\ast =
f(z^\ast, x)\) of a deep equilibrium model~\cite{bai2019deq}.

Two choices make that well posed. The loop starts from noise and re-reads its
input at every turn, through an adapter over the concatenated state and
input~\cite{geiping2025recurrentdepth}: a fixed point that could not see \(x\)
after the first turn could not depend on it. And every turn computes the same
function - each block sees one depth index for its place in the loop, not one
per turn taken - because a loop whose function changes at each turn has no
fixed point to find. Training and inference share the solve; no loop count is
sampled. The gradient is Jacobian-free~\cite{fung2022jfb}: the state is
detached at the start of every turn, so backpropagation runs through the last
turn only, from a state at the fixed point, and memory does not grow with the
number of turns.

The test the halting gate applies becomes the definition. A gate stops when
another turn would change nothing; here the answer is whatever another turn
would not change.

\ifpaperHarmonicThesis The solve also makes the information-density conjecture
literal, and harder on itself than it first looks. ``Early positions settle
toward a fixed point while the tip stays live'' becomes a residual read per
position at exit - but, as Section~\ref{sec:harmonic} notes, causal propagation
gives that shape a reason without any harmonics at all. The reading that can
carry weight runs along time rather than depth: whether each token's fixed point
sits closer to the previous token's than to a random token's of the same
sequence, and whether a solve started from the previous token's answer settles
in fewer turns than one started from a random token's. Closeness that random
pairs share is one component every token carries - a hum - and says nothing
about order; only the margin over random pairs is about the
sequence.\paperEquilibriumReading{}\fi

\paperHaltingFigure
