---
# Section 3.2, the claim the section exists for: bias and variance sit in
# separate parameters with separate gradients, and the split is claimed to
# be clean, not merely present.
section: manifold
order: 28
requires:
  thread: blind_watchmaking
---

The point is that these are \textit{separate parameters with separate
gradients}. The smoothness prior controls the bias term; the delta's projection
and its bounded envelope control the variance term. Lowering one does not
mechanically raise the other. Separate parameters prove little by themselves -
any network with a bias vector has a constant term and an input-dependent one -
so the claim is not that the split exists but that it is \textit{clean}, and
this section closes on the measurement that would show it is not. If it is
clean, the U-shaped curve has become a two-dimensional manifold, and we have
coordinates on it.
