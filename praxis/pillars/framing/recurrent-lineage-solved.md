---
# Closes recurrent-lineage for a loop solved to a fixed point (folds_depth):
# it carries no loop-specific parameters by construction, and its turn count
# is a ceiling and not a setting. States what is not tested. Sibling of
# recurrent-lineage-per-pass.
section: turning
order: 34
requires:
  recurrent_steps: [">1"]
  folds_depth: ["True"]
---

This run takes the other side of the second warning on purpose. A loop solved to
a fixed point has to compute one function at every turn, so it carries no
loop-specific parameters at all: specialization by loop and a fixed point
exclude each other, and the run trades the first for the second. Its loop count
is not a setting to sweep either. The budget of \paperRecurrentSteps{} turns is
a ceiling, and the number taken is wherever the state stops moving. Whether a
loop that stops itself avoids the instability reported at high loop counts, or
only hides it, is not something this run has tested.
