---
# "Information density." Extracted from next/information_density.md
# (2026-07-01): the boxes-and-arrows picture of causal LM assumes uniform
# per-token information density; the harmonic latent pushes density to the
# window's extremes (hum at the head = low-frequency corpus rhythm / bias,
# chirp at the tip = input-conditional deviation / variance) - constitutively,
# where vanilla transformers only improvise the same structure (attention
# sinks, massive activations). Discussed in sec:harmonic, "The outer
# representation"; drawn in fig:density. 2026-12-07: the first deviation probe
# (August) read flat on a loop never shown to settle; the falsifier now names
# a settling loop, the untrained null and causal propagation as the rival
# (framing/rim-information-density.md and rim-density-measurement.md;
# next/information_density.md).
# Companion to developmental-revert (order 18), which reads the same depth
# loop for punctuated returns to the basis - this one reads it for where the
# deviation sits.
tag: Information density at the rim
order: 19
cite: [xiao2024streamingllm, sun2024massive]
---

Information density - the share of the representation's distinguishing
content carried at each position - is uniform by assumption in the consensus
regime, but a harmonic latent pushes it to the edges of the window: a slow
hum anchored at the head and an input-conditional chirp at the tip. Wherever
a recurrence is harmonized, early positions should therefore settle toward a
fixed point while the tip keeps moving, and that gap should widen as the loop
runs deeper. The claim fails if, on a loop that settles, the head and the tip
move equally, or the gap widens no faster than causal error propagation alone
would widen it. Movement is read both in norm and in which learned symbol
each state occupies, since a single flipped bit can change the geometry
without changing the norm.
