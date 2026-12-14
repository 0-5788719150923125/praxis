---
# Where the depth loop comes from and what is known about it at scale, for any
# run that revisits its layers (depth > num_layers): Geiping et al.'s
# recurrent-depth model as the source, and Ekbote et al.'s loop-scaling study
# as the evidence and the two warnings. Claims about both are limited to
# their abstracts.
# What this run does about the warnings follows in recurrent-lineage-per-pass
# or recurrent-lineage-solved.
section: turning
order: 33
requires:
  recurrent_steps: [">1"]
---

The loop has a lineage. Praxis took it from the recurrent-depth model of Geiping
et al.~\cite{geiping2025recurrentdepth}, which iterates one recurrent block in
latent space and so unrolls to arbitrary depth at test time, where mainstream
reasoning models scale their compute by producing more tokens. Their proof of
concept is 3.5 billion parameters trained on 800 billion tokens. Praxis keeps
the move and drops the scale: depth is set above the layer count, so the state
that leaves the stack re-enters it and the same weights are applied again, up to
\paperRecurrentSteps{} times in this run.

That arrangement has since been studied systematically as the looped
transformer. Ekbote et al.~\cite{ekbote2026loop} train dense decoder-only models
from scratch, up to a billion parameters and 32 loops, and find that looping the
full transformer generally gives the strongest quality at a fixed parameter
budget, which is the regime this paper works in, while looping a middle block
returns more when training compute is the constraint. Two of their other
findings are warnings. Adding loops is not uniformly beneficial: gains
eventually saturate, reverse, or become unstable. And forcing every loop to use
the same weights limits what deeper looping buys, which they address with small
low-rank adapters specific to each loop.
