---
# Enables only in recurrent mode - when the same physical layers are revisited
# across depth (depth > num_layers). Arc attention/GLU make the per-step turning
# explicit via current_depth - but only when the run actually builds them, which
# is why that sentence is now the paperArcTurning inline (it omits itself when
# neither module is configured). Both counts in the prose are inlines
# (paperPhysicalLayers x paperRecurrentSteps) rather than literals: this used to
# say "in calm-d, two physical layers", which was wrong on every other recurrent
# run and put a CALM run name in front of readers of a byte-latent paper.
# Off for a loop solved to a fixed point (folds_depth): every turn there is one
# function, not a re-forming under per-depth modulation, and halting-equilibrium
# takes this place.
section: scaling
order: 30
requires:
  recurrent_steps: [">1"]
  folds_depth: ["False"]
proofs: [lemma-xor-circle]
---

The watch has a second axis of motion, and it is the one the architecture
actually runs on. In recurrent mode Praxis does not stack a distinct gear per
layer; it applies the same small mesh again and again - here \paperPhysicalLayers{}
physical layers turned over \paperRecurrentSteps{} recurrent steps - so depth is
not a taller machine but the same machine revisited.\paperArcTurning{}

This is the watch again, rotated into the depth dimension. At each step you turn
the gear and force the geometric structure to comply: the field is not advanced
but re-formed, re-asserted under a per-depth modulation rather than enumerated
position by position. What moves is not the data through a pipeline but the
shape itself, conforming at every turn to the focal point of the computation -
the attention that constructs it. The recurrent step is the hand sweeping the
dial; the mesh stays a mesh because the same teeth, revisited, hold it in
unison across all \paperRecurrentSteps{} turns.

Read continuously, the dial is time itself: not a line of ticks but a full turn
projected outward from the focal point over an interval, with the
\paperRecurrentSteps{} recurrent steps as stages sampled around it. Enter
XOR: the smallest function no linear model can separate, and its
four configurations sit at the corners of a square - but lay those corners on a
circle and parity becomes separable by a single phase, read off as position
around the turn. The recurrent loop is an approximation of exactly that circle:
four corners, sampled here in \paperRecurrentSteps{} turns of the same small
mesh, each step advancing the angle toward the configuration the field must
resolve. The model never computes XOR at a point; it rotates the whole field
until the answer falls at the right phase - the gears turning, in depth, around
a parity the geometry already knows how to hold.
