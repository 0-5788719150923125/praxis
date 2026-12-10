---
# Section 3.2 ("The outer representation"), standard-tokenization variant: no
# codec, no patch, so the two-pole structure has nothing to attach to. Rather
# than assert a duality this run does not have, the fragment says so and hands
# the section's argument to the sinks, which is where the surrounding prose
# (ghostmax at the head, and dropoff at the tip when the run builds it)
# carries it anyway.
section: outer
order: 10
requires:
  codec_mode: [standard]
---

This run has no codec and no patch, so the two-pole structure has nothing to
attach to: the objective is next-token cross-entropy at every position, the
interior-running regime described above, and the addressed unit is the
per-position feature field the harmonic head writes over rather than a
compressed span. \ifpaperGhostmax The outer reading therefore rests entirely on
the attention \ifpaperDropoff sinks\else sink\fi{} below rather than on a pair
of objectives - which is worth stating plainly, because it makes this run the
control for the claim. If pressure migrates to the rim here, where no codec is
pinning the ends, \ifpaperDropoff the sinks are doing that work on their
own\else the ghost is doing that work on its own\fi.\else Nor does it build
either attention sink below, so nothing in this run pins the ends of the
window: it is plain causal learning, and a control for the outer reading only
in that a rim found here would be one the architecture never asked for.\fi
