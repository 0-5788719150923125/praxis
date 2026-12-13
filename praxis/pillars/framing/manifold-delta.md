---
# Section 3.2, second half: the input-conditional delta on the amplitudes,
# read as variance, and the delta norm that measures it. Thread prose; the
# delta_instance inline reports the run's own.
section: manifold
order: 24
requires:
  thread: blind_watchmaking
---

\textbf{Variance is the input-conditional deviation.} The decisive architectural
step was to stop forcing one static field on a corpus that mixes registers -
dialogue, code, prose. A static grid must compromise across all of them, and the
compromise degenerates into a content-blind side channel that the rest of the
model has to route around. The fix makes the amplitudes a baseline plus an
input-conditional delta:
\[
a \;=\; a_{\text{static}} \;+\; \Delta_\phi(\text{context}),
\]
where $\Delta_\phi$ is a zero-initialized linear map from the causal mean of the
context up to each position, in the spirit of delay
embeddings~\cite{takens1981}, so the field begins as the trained static prior
and \textit{anneals} into input dependence. It acts through a bounded envelope
on the amplitudes, $1 + \delta\tanh(\cdot)$ with fixed depth $\delta$, which
keeps the baseline dominant without a penalty whose weight would have to be
chosen. The static baseline carries the bias; the delta carries the variance. A
diagnostic, the \emph{delta norm} $\mathrm{rms}(\Delta
b)/\mathrm{rms}(b_{\text{static}})$ - the ratio of the field the delta adds to
the standing field - reads how much variance the model is choosing to add. Zero
means pure bias; a small bounded value means structured variance on top of a
stable prior.\paperDeltaInstance{}
