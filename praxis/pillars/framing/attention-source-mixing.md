---
# Keys and values from the solved loop's own history (praxis/attention/
# source_mixing.py, --kv-mixing loop_history; byte-latent-n). Follows
# halting-equilibrium: each turn's attention reads a learned mix of its input at
# that turn and the two before it. States the information-density reason to
# expect near-equal late turns to carry anything, the risk that the answer comes
# to depend on the path, and the readings that tell the two apart; splices the
# measured values through paperSourceMixingReading.
tags: [loop]
order: 20
requires:
  halting_type: [equilibrium, equilibrium_confirmed, equilibrium_sloped]
  kv_mixing: [loop_history]
  recurrent_steps: [">1"]
---

In this run the solve also remembers how it got there. At every turn, the
attention's keys and values are built from a learned mix of the state at this
turn and at the two turns before it, in the manner of cross-layer key-value
source mixing~\cite{zhang2026whitematter}, with turns standing in for layers:
every depth of the computation reads a different set of three. The mixing
weights are signed and unnormalized, so the mix can take a difference as easily
as an average, and the result is rescaled to the current state's magnitude, so a
difference between nearly equal states is read as a direction rather than lost
as a small number. Only the last turn carries gradient; the earlier states enter
as constants.

Near a fixed point the last few turns differ by little, and a reading of
magnitude would call them copies. \ifpaperHarmonicThesis The information-density
conjecture says that is the wrong reading: what changes little can still change
shape. Here the claim takes a precise form. \fi Close to \(z^\ast\), each turn
applies the loop's Jacobian at the answer once more, so the late turns perform
power iteration on it: the direction of their difference converges to the
direction in which the answer is softest, and the ratio of successive
differences to how firmly it is held there. Both belong to the fixed point, not
to the path. The fixed point holds them only implicitly; the history hands them
to the next turn for free.

The size and sign of those differences, though, are set by where the solve
began and where it stopped. Training starts every solve from noise, which makes
any reliance on them noise to the loss. Three readings tell geometry from path:
whether solves begun from different starts still end at one answer; how many
bits are lost when the earlier turns' states are replaced by the current one;
and how far the answer moves when the solve continues to a tenth of its
tolerance, which a model leaning on the size of its last moves rather than
their direction would fail.\paperSourceMixingReading{}
