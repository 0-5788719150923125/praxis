---
# Closes recurrent-lineage for a loop unrolled under a per-depth modulation:
# the framework's loop-specific parameters are the per-pass activation bank
# (praxis/activations/depth.py). States what is not measured. Sibling of
# recurrent-lineage-solved.
section: turning
order: 34
requires:
  recurrent_steps: [">1"]
  folds_depth: ["False"]
---

Praxis's answer to the second warning is of the same kind and smaller. Wherever
a block's activation has parameters of its own, the framework holds one copy per
pass, so the passes share every weight matrix and differ in the shape of their
nonlinearity: a few values per feature for each pass, where the adapters add a
low-rank correction to each loop's weights. Whether that is enough
specialization is not something this paper has measured. On the first warning it
has no result either. The loop count here is a configuration choice, and nothing
in this run shows where its own returns saturate.
