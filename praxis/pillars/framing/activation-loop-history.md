---
# The activation that reads its own previous turn (praxis/activations/
# loop_history.py, activation_type {type: loop_history, values: [...]}).
# Follows halting-equilibrium and attention-source-mixing: the solve is already
# introduced, and this is what the nonlinearity does inside it. States the
# mechanism, what it cannot change (the fixed points) and what it can (the
# path), and the reason to doubt it is learned under a last-turn gradient;
# splices the measured weights and swap cost through paperLoopHistoryReading.
# Names no wrapped activation: activation-serpent reports that where it runs.
tags: [loop]
order: 30
requires:
  activation_mode: [loop_history]
  halting_type: [equilibrium, equilibrium_confirmed, equilibrium_sloped]
  recurrent_steps: [">1"]
---

The loop also gives the nonlinearity a second look at the same unit. An
activation is ordinarily a fixed curve applied to one number and then forgotten,
and on a bounded input any curve that is not a polynomial gives a network the
same class of functions~\cite{leshno1993nonpolynomial}: a curve chosen with care
changes the bias and leaves the reach where it was. A curve can do more only by
breaking one of its two habits, that it sees one number and that it keeps none.
Continuous Thought Machines~\cite{darlow2025ctm} break the second: each neuron
owns a small private network that reads a history of its own pre-activations
across internal ticks. This run does the smallest version of that inside the
solve. Each unit keeps the pre-activation it received on the previous turn and
computes \(y = f\bigl(a_t + \alpha\,(a_t - a_{t-1})\bigr)\), with one learned
\(\alpha\) per unit, zero at initialization, and the earlier value entering as a
constant. A positive \(\alpha\) pushes a unit further the way it last moved; a
negative one holds it back.

Two things follow by construction. The first turn has no previous turn and
\(\alpha\) starts at zero, so the model begins as the one without the read.
And at a fixed point \(a_t = a_{t-1}\), so the term is absent there: the read
cannot move the places where the loop comes to rest, and nothing can be stored
in it. What it changes is the path: how many turns a solve takes, which of its
resting places attract, and where a solve that runs out of turns is left
standing. That makes it a relaxation step, learned per unit. Solvers for
equilibrium models have been learned before~\cite{bai2022neuralsolvers}, as a
separate network around the layer; here the step sits inside the layer's own
units and is trained by the task loss alone.

That last clause is also the reason to doubt it. The gradient reaches only the
last turn, the one where the units have all but stopped moving, so \(\alpha\)
is fit where its input is smallest and acts on the early turns, where it is
never graded. A solve that takes fewer turns in this run was not asked to; it
is a side effect of fitting the turn that carries the loss. Two readings say
whether the read is used anyway: the size of \(\alpha\) across units with the
share that push rather than hold back, and the bits lost on held-out text when
every unit is denied its previous turn.\paperLoopHistoryReading{}
