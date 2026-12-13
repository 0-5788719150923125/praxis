---
# Section 7: does observing the model change what it learns? The weak,
# measurable form - three artifacts (state-mutating reads,
# measurement-induced rounding, self-ingested timestamps) and the two-arm
# ablation the remote-expert pool allows.
section: constructor
order: 30
requires:
  thread: blind_watchmaking
---

The measurement analogy invites a sharper question than the one it usually
settles for: if observation participates in the observed, does \textit{our} act
of observing the model - snapshotting its spectrum, sampling its state - change
what it learns? The quantum reading is metaphor, and we keep it as such. But a
harmonic field is a standing wave over the full (position, feature) computation,
and therefore non-local: a perturbation injected at one cell rides the field to
the rest rather than staying put. So a harmonic model should be \textit{more}
sensitive to impure observation than one whose features are independent, and the
weak, measurable form of the question follows directly. Three of its artifacts
are mundane and real. First, a measurement that mutates state rather than
reading it purely is a literal observer effect - we have already seen one, where
a background thread flipped the model's train/eval flag mid-forward and changed
gradients that gate on it; harmonics propagate such a perturbation instead of
localizing it. Second, \textit{measurement-induced rounding}: observation forces
dtype boundaries a pure forward pass avoids (snapshots cast; the inverse
transform is sensitive in its low-order bits), and on the exponential edge of
Section~\ref{sec:scaling} rounding can amplify rather than wash out - precisely
where the field is most plastic. Third, the run writes records of itself into
its own training distribution. At launch the framework renders the model's
blueprint to the terminal on a time-ramped curve and stamps the elapsed
wall-clock as a rate - a number set by disk caches, scheduler jitter, and
thermal state, not by the seed - and rewrites the LICENSE copyright line with
the instant of observation expressed as a fractional year (\paperLicenseEpoch{}
at this build), which is then committed. Because the repository is part of the
corpus the model trains on, the model ingests the timestamps of its own
observations: running the experiment edits the experiment's data. The first two
artifacts are testable as a diff between a watched run and an unwatched one from
the same seed, against a non-harmonic control that isolates the field's
non-locality. The third qualifies what ``unwatched'' can mean: the two arms can
never share execution timing, so the complete control is a deterministic,
bit-for-bit replay of the entire input timeline - what speedrunners call a
tool-assisted run - and anything short of that bounds the effect rather than
isolating it. The strong form is the architecture's own: the remote-expert pool
the framework runs is, by construction, a passive observer of the model's
batches whose gradients never return, so drawing that single coupling - observer
to participant - is a clean two-arm ablation of whether being watched, when
watching also feeds back, changes which patterns manifest.
