---
# The paper's "orthogonal axes is an interpretation, not a theorem" sentence as
# a falsifiable conjecture. The orthogonality of the two subspaces is free
# (spectral theorem); the content is the *vanishing cross-curvature* - that the
# two can be reduced at once, with no Pareto tradeoff. The resampling clause is
# what ties the two parts to the classical definitions. Paired roadmap item: the
# per-part ablation read, the cross-curvature estimate, and a resampled retrain.
tag: Bias and variance as orthogonal axes
order: 15
---

The static field and its input-conditional delta carry the bias and the variance
of a harmonic latent - the part fit to the whole corpus, fixed across inputs,
and the part that responds to the particular case - and they occupy orthogonal
subspaces whose loss cross-curvature vanishes, so the error each one carries can
be lowered together rather than traded along a frontier; the claim is falsified
if the cross-curvature between the two parameter groups stays bounded away from
zero, if the error each part accounts for, read by ablating it, trades off
against the other's over training, or if retraining on resampled data moves the
static field as much as it moves the delta. Orthogonality alone is not
sufficient: by the interference-capacity proposition the variance axis carries
configurations only while the input-conditional spectrum stays spread, so a
delta whose amplitudes concentrate alongside the static baseline - or decay with
the $1/f^{\alpha}$ envelope instead of resisting it - leaves the axes orthogonal
and the second one empty, which refutes the useful form of the claim.
