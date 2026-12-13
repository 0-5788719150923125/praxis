---
# Conjecture: a regime in which the model mostly does not transform, and
# what separates sequences is a sparse scatter of deviations on a shared
# standing shape. Its falsifier is the concentration of the delta.
section: outer-closing
order: 20
requires:
  thread: blind_watchmaking
---

Pushed one step further - and now firmly into conjecture - the same machinery
suggests a regime in which the model \textit{mostly does not transform at all}.
\ifpaperGhostmax A head that falls silent through its ghost is an identity on
the residual stream, contributing nothing; and with\else With\fi{} the
input-conditional delta held small against the standing static baseline
(Section~\ref{sec:manifold}), the field a sequence sees is dominated by the
input-\textit{independent} corpus rhythm. The transform is then nearly the same
for every input, and what separates one sequence from another is a sparse
scatter of large deviations on a shared standing shape - the smoothness prior
carrying that shape forward, each feature entering with a velocity and only now
and then kicked off it. Read this way the computation is \textit{event-driven}
rather than a fresh dense map at every step, closer in spirit to the sparse
activity of spiking systems - a point of contact with biological plausibility we
flag as motivation, not as a claim that the architecture is neural. It is
checkable in diagnostics already reported: the delta norm measures how much
deviation is added, and how \textit{concentrated} that deviation is across
positions and features is the sparsity this reading predicts - a diffuse delta
would refute it. It leaves open the further question, which we do not attempt
here, of whether a downstream consensus - a vote taken over decoded candidates
rather than a single argmax - could itself raise such events and fold them back
into the field.
