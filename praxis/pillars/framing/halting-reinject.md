---
# kl_log_reinject (praxis/halting/reinject.py): Huginn's recurrence under the KL
# gate - noise start, input re-read every turn, per-position exits at inference.
# Follows halting-log-prior.
section: scaling
order: 42
requires:
  halting_type: [kl_log_reinject]
  recurrent_steps: [">1"]
---

The loop the gate watches is itself built to converge. Its state starts from
noise, and every turn reads the decoder's input again through an adapter over
the concatenated state and input~\cite{geiping2025recurrentdepth}, so the input
shapes every turn rather than only the first. At inference each position exits
on its own: once its turn-to-turn divergence falls under the threshold its
state is frozen, later positions still attend to it, and the pass ends when the
last position has exited. The threshold is anchored on a running average of
the first refinement - the second turn against the first - never on the jump
out of noise, which every position would clear at once.
