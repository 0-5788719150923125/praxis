# The figure-eight: a loop that is unstable at rest and settled by noise

> Status: **preliminary experiments run, nothing built in Praxis** (2026-11-29).
> The idea: where a recurrent loop passes through itself, activations that
> coincide with ones from half a loop earlier are destroyed, car by car, and only
> the rest drive on. Nothing like it was found in about twenty-five searches and
> fifteen checked papers, which is "not found", not proof. In a small trained
> loop (section 8) a crossing makes the loop extrapolate to strings eight times
> its training length on 25 of 36 seeds, against 6 of 36 for a plain loop.
> Destroying cars at random does the same (22 of 36), so on that task the
> crossing's own rule does nothing that dropping part of the state does not. Scripts: `tools/probe_noise_loop.py`, `tools/probe_tube_crossing.py`,
> `tools/probe_loop_laps.py`, `tools/probe_crossing_toy.py`,
> `tools/probe_night_toy.py`.

---

## 1. Where this lands

| Piece of the idea | Status | Evidence |
|---|---|---|
| Weights that are unstable alone and stable under noise | Known since 1992, in random networks | Molgedey et al.; Rajan et al.; toy A below |
| That regime is good for something | Known, in random networks | Schuecker et al.: sequence memory peaks where the network is locally expansive but not chaotic |
| Noise recovers what the weights already hold | Known | Power iteration, Hopfield retrieval, diffusion; toy B below |
| Extreme depth in a tiny looped model | Active field | Tiny recursive models; 16 to 512 steps lifts hard Sudoku from 59% to 88% |
| A phase and a magnitude carried around the loop | Published two months ago | *Rotate the Loop*: a rotation per pair of dimensions, tested on language at 60M to 370M |
| Noise at the first lap of a language-model loop | Already in Praxis | `kl_log_reinject` (Geiping et al.) |
| Noise at every lap of a language-model loop | Tried, did not help | Geiping et al., Remark 3.1, preliminary |
| Noise at every lap, with something that selects | Works, on puzzles | Probabilistic TRM: Sudoku 87% to 99% with parallel noisy rollouts and a learned selector |
| Stop when the remainder is only noise | Classical outside neural loops | Morozov's discrepancy principle; residual whiteness |
| The crossing read as plain subtraction of a delayed copy | Known | Learned AMP's Onsager term; momentum streams in transformers |
| **The crossing, car by car: activations that coincide with ones from half a loop earlier are destroyed** | **Not found** | Section 5, `tools/probe_tube_crossing.py` |
| The crossing collapsed to one meeting of whole states (overlap removal) | Not found in looped models. The math is Lanczos, 1950 | Section 5, toy C |
| **A loop that cannot rest, because a state that stops changing destroys itself** | **Not found** | Section 5 |
| **A rule that ties the noise level to the loop's gain** | **Not found** | Probabilistic TRM hand-picks the level per task |
| **Halting calibrated by the injected noise** | **Not found** | Section 6, item 1 |
| **A language-model loop trained to be expansive on purpose** | **Not found**, and the literature treats it as a failure mode | Section 4 |

---

## 2. The idea, stated exactly

The first version of this thread said noise cannot add knowledge. That stands,
and the refinement is the better statement: **noise does not discover anything.
It is a way to read out what the weights already hold.** The weights carry the
bits. Noise plus iteration is a retrieval procedure.

The proposal that follows from it: shape the weights so the loop does not settle
by itself, and let the noise injected at each lap be what settles it. Thinking
would then be the settling.

Two readings of "unstable" matter, and they behave differently:

- **Without normalization** (a plain saturating network): unstable means chaotic.
  Two nearly equal states drift apart forever. Noise pushes units toward
  saturation, which lowers their gain, and past a critical noise level the chaos
  is gone. Toy A.
- **With normalization** (every Praxis loop, since SandwichNorm is required
  here): the state cannot blow up, so unstable means directions compete and the
  one with the highest gain takes everything. Noise sets a floor that a direction
  has to beat. Toy B. This is the reading that applies to Praxis.

---

## 3. Two toys for the noise

**A. Chaos removed by noise.** `h' = tanh(g J h + s * noise)`, 400 units, `J`
random. The largest Lyapunov exponent is positive when the network is unstable.
"Twin distance" starts two copies in different states, feeds both the same noise,
and reports how far apart they end.

| Gain `g` | `s`=0 | 0.3 | 0.6 | 1.0 | 1.5 | 2.5 |
|---|---|---|---|---|---|---|
| 0.8, exponent | -0.195 | -0.334 | -0.496 | -0.657 | -0.808 | -1.031 |
| 1.5, exponent | **+0.058** | +0.029 | **-0.042** | -0.143 | -0.256 | -0.441 |
| 1.5, twin distance | 0.689 | 0.384 | **0.000** | 0.000 | 0.000 | 0.000 |
| 2.5, exponent | +0.233 | +0.226 | +0.207 | +0.171 | +0.110 | **-0.012** |
| 2.5, twin distance | 1.137 | 1.130 | 0.942 | 0.743 | 0.540 | **0.000** |

So the proposal is real in its plainest form. At gain 1.5 the weights alone never
settle, and with enough noise two copies land on the same path to four decimal
places. Note what "stable" means here: not a resting point, but a path that
depends only on the noise it was given and no longer on where it started.

**B. A noise floor in a normalized loop.** One stored direction `u` with gain
`g`, the state renormalized every lap, noise of size `s` added every lap, started
from pure noise. The closed form for how much of the final state lies along `u`
is `sqrt(1 - s^2 / (g^2 - 1))`, and zero once `s^2 > g^2 - 1`.

| `g` | `s`=0 | 0.3 | 0.6 | 1.0 | 1.5 |
|---|---|---|---|---|---|
| 1.2 | 1.000 | 0.893 | 0.440 | 0.029 | 0.024 |
| 1.5 | 1.000 | 0.963 | 0.845 | 0.456 | 0.033 |
| 2.0 | 1.000 | 0.985 | 0.938 | 0.818 | 0.507 |

Measured values match the closed form to two decimals. Two things to take from
it:

- **Noise in, structure out.** Started from nothing but noise, the loop returns
  the stored direction. This is the reframing made literal.
- **Without noise the loop is equally sure of everything.** The `s`=0 column is
  1.000 whether the weights hold the pattern strongly or barely. With noise, the
  answer is strong only in proportion to how strongly the weights hold it, and
  below a threshold the loop returns nothing. A tiny model that produces fluent
  nonsense has no such floor.

Both are toys with one random matrix or one stored direction. They show the
mechanism exists. They say nothing about a trained language model.

---

## 4. What the literature says

**The phenomenon.** Molgedey, Schuchhardt and Schuster (1992) showed noise
suppresses chaos in random discrete-time networks. Rajan, Abbott and Sompolinsky
(2010) showed a stimulus does the same. Schuecker, Goedeke and Helias (2018)
found a regime that is locally expansive but not chaotic under noisy drive, and
that sequence memory is best there, not at the classic edge of chaos. All three
are random networks that were never trained.

**Trained loops go the other way.** Lim et al. (2021) inject noise into recurrent
states during training and show it pushes toward more stable dynamics: noise used
to make a stable model more stable. The 2026 looped-transformer papers treat a
spectral radius above 1 as failure. Labovich: below 1 the loop forgets its input,
above 1 no fixed point is reached, at 1 convergence is very slow and gradients
can explode. The recommended fixes are normalization and lower learning rates.
Praxis has seen the same thing from inside: a trained block here contracts at a
rate that does not depend on the input, which is what collapsed the halting
distribution to one exit.

**One result cuts toward the idea.** Krishna et al. (2026) extend a tiny
recursive model from 16 to 512 steps and hard-Sudoku accuracy rises from 59.2% to
87.5%. Finished states are contractive along the direction of travel while the
local Jacobian "keeps strongly expanding directions." A trained tiny loop already
sits in something like the expansive-but-stable regime. It was found there, not
designed to be there.

**Noise in looped language models.**
- First lap only: Geiping et al. start the state from noise and re-read the input
  every step. This is `kl_log_reinject` in `praxis/halting/reinject.py`.
- Every lap, in training: the same paper tried it and found it did "not ... help
  in our preliminary experiments." That is one remark about one design whose loop
  is trained to converge, so it does not test an expansive loop. It is still the
  only direct evidence, and it is negative.
- Every lap, at inference, with a selector: Probabilistic TRM adds noise to an
  already trained puzzle model, runs parallel rollouts, and lets a learned head
  pick. Sudoku-Extreme goes from 87.28% to 98.75%. The noise level is chosen by
  hand per task (0.2 to 1.0) with no rule and no stability analysis.
- A retrofit study reports that unguided noise raised diversity and did not
  produce new correct answers.

The pattern across these: **noise pays when something selects among its
outcomes, and has not been shown to pay inside a single pass.**

**The figure-eight itself.** A disc with a direction and a magnitude at each
point of the loop is a complex number per pair of dimensions. *Rotate the Loop*
(Zemtsov et al., 2026) builds the loop's transition from exactly that: a free
phase per pair, a magnitude per group, tested on language modeling. That paper
covers the tube and the disc. It has no crossing. Predictive-coding language
models exist as a training rule ([predictive_coding.md](predictive_coding.md),
declined here on speed), and Energy-Based Transformers (Gladstone et al., ICLR
2026) already own "thinking is iterating until an energy settles."

---

## 5. The crossing

An earlier draft of this note read the crossing as subtracting a delayed copy
and set it aside. That was a misreading. Subtraction is linear and total: where
the two passes differ, the older one comes through negated and mixed in. The
picture is two lanes of traffic where **the cars that meet are destroyed and the
rest drive on untouched.** Matched content vanishes, unmatched content survives
as it was. That is a different operation, and it has three readings:

1. **Overlap removal.** The state arriving at the crossing loses whatever part of
   it lies along its own earlier laps. The rest continues. Tested below.
2. **Feature by feature.** For two passes `a` and `b`, the survivors are
   `relu(a - b)` in one lane and `relu(b - a)` in the other. Equal amounts
   cancel, and each lane keeps only its excess. Untested.
3. **Token by token.** Tokens of one pass that closely match tokens of the other
   are deleted, so the sequence shortens as the loop runs. Untested.

**Toy C: overlap removal.** Five stored directions with gains 3.0, 2.5, 2.0, 1.6
and 1.3 in 1,000 dimensions, the loop started from noise. "Plain" is the loop
with no crossing. "Last two" removes overlap with the two previous laps, "all"
with every earlier lap. The numbers are how much of each stored direction the
loop's laps hold, strongest first.

| Noise | Crossing | After 10 laps | After 40 laps | Final state alone |
|---|---|---|---|---|
| 0 | plain | 1.00 1.00 1.00 1.00 1.00 | same | 1.00 0.00 0.00 0.00 0.00 |
| 0 | all | **stops itself at lap 6**, holding 1.00 1.00 1.00 1.00 1.00 | | |
| 0.2 | plain | 0.98 0.96 0.25 0.09 0.07 | 1.00 1.00 0.48 0.20 0.23 | 1.00 0.00 0.00 0.00 0.00 |
| 0.2 | last two | 1.00 0.99 0.95 0.28 0.05 | 1.00 1.00 0.98 0.68 0.30 | |
| 0.2 | all | 1.00 0.99 0.98 0.81 0.08 | 1.00 0.99 0.98 0.94 0.78 | |
| 0.5 | plain | 0.81 0.89 0.17 0.07 0.06 | 1.00 0.99 0.30 0.17 0.22 | 0.98 0.01 0.00 0.00 0.00 |
| 0.5 | all | 0.97 0.95 0.59 0.04 0.05 | 0.97 0.95 0.87 0.59 0.31 | |

Three things happen, and each matches the picture:

- **The loop ends when there is nothing left to say.** With no noise, nothing
  survives the crossing at lap 6. The weights hold six distinct things (five
  stored directions and the background), and the loop stops at exactly that
  count without being told. The plain loop never stops and never changes: its
  final state is the single strongest direction however long it runs.
- **Depth stops repeating and starts enumerating.** Under noise the plain loop
  keeps the two strongest directions and loses the rest. The crossing recovers
  the third and fourth, and most of the fifth at low noise.
- **What survives falls to the level of the noise when the work is done.** At
  noise 0.2 the survivor's size runs 0.62, 0.74, 0.47 over the working laps and
  settles at 0.22, 0.21. So "halt when what survives is only noise" needs no
  threshold beyond the noise that was injected. This is where the crossing and
  the noise idea become one design.

**What this is, mathematically.** A plain weight-tied loop is power iteration: it
converges to the dominant direction and throws its history away. A loop that
removes its overlap with its own past is the Lanczos iteration (1950), or Arnoldi
for a general operator. That family is why conjugate gradient beats gradient
descent, by a square root in the number of steps on linear problems. The gain
from the crossing is established there. So the idea is not new mathematics. It
is an old and very good algorithm that the looped-transformer literature has not
picked up.

**What the looped-model literature has instead.** Each of these was checked in
the paper, and none removes a state's overlap with its own earlier laps:

- *Orthogonal residual updates* (Oh et al., 2025): a block's output loses its
  component along the stream it is added to. Feedforward networks, within one
  layer, no loop.
- *OrthoInj* (Huang et al., 2026): the carried state is projected off the
  injected **input**, not off earlier laps.
- *InfiLoop* (Li et al., 2026): the state is a weighted average of its earlier
  laps. All weights are positive, so it blends and never cancels.
- *Momentum Streams* (Gai et al., 2026): a velocity stream makes the forward
  pass second order in depth. Not weight-tied, and no cancellation.
- *Training-Free Looped Transformers* (Chen et al., 2026): Anderson acceleration
  and heavy-ball over loop laps of a frozen model. Both mix earlier laps, and
  both lost to the default (Anderson by 0.96 points, 18 at worst). That is a
  caution: history-mixing bolted onto a model not trained for it did not help.
- *Quotient residual halting* (Park and Rusch, 2026): halts when a lap changes
  the state only by a phase rotation. The nearest halting rule, and it compares
  consecutive laps only.
- *Cog Attention* (Lv et al., 2024): negative attention weights delete a token's
  contribution inside one layer. The nearest thing to reading 3, and it does not
  act across laps.

Readings 2 and 3 returned nothing at all in search.

**Why it might not pay, stated plainly.**
- With no noise, the plain loop's laps span the same space as the crossing's
  (first row of the table). A readout that sees every lap could recover the same
  thing in principle. The crossing's advantages are that one state carries
  something new each lap, that it survives noise, and that it stops itself.
- The readout has to see the survivors of every lap, not only the last state. A
  loop that hands on only its final state gains nothing.
- The toy is linear and symmetric. A transformer block is neither. Removing
  overlap with only the last two laps is exact for a symmetric operator and is
  visibly weaker under noise in the toy, so a real block probably needs every
  earlier lap, which costs one projection per lap per position.
- A trained loop might already do this inside its own state. The measured
  behavior here (contraction at a rate that ignores the input) says the current
  one does not.

### The crossing has extent

Toy C collapses the crossing to one meeting between whole states. The picture is
not that. The crossing is a region with length in both lanes, and it is worked
through car by car. Taken literally (`tools/probe_tube_crossing.py`), with lane A
flowing west to east and lane B flowing south to north:

- **Shape.** Two equal tubes crossing at right angles overlap in neither a sphere
  nor a cube. It is the solid between them (volume 5.33 for radius 1, against
  4.19 for the sphere and 8 for the cube). Sliced level, it is a square at every
  height: largest at mid-height, shrinking to a point at the top and bottom.
- **Room for contact grows and fades, but the collisions come early.** One disc
  of lane A touches lane B along a thin line as it enters, over its whole face at
  the center, and along a thin line as it leaves (0.00, 0.78, 0.94, 0.99, 1.00 of
  the disc from edge to center). That is only the room available. Cars are being
  destroyed the whole way, so many are gone before the middle: at density 0.2
  the quarter of the crossing where both lanes are entering holds 41% of all
  collisions, and the quarters where one lane is entering and the other leaving
  hold 16% and 17%.
- **One disc meets a run of samples.** A's disc stands across lane B, so each
  upright strip of the disc lies in a different sample of B. **A car's position
  across its own lane decides which samples of the other lane it can meet.** The
  two lanes share only height.
- **The meeting rule.** A car of A (sample `i`, south-north slot `n`, height `h`)
  and a car of B (sample `j`, west-east slot `e`, height `h'`) meet only if
  `h = h'` and `i + n = j + e`. One slot across is worth one sample along.
- **Order decides.** A car meets the other lane's samples in a fixed order,
  leading samples first. Once destroyed it meets nothing further, so the later
  ones pass untouched.
- **Direction leaves a mark.** With random cars at density 0.2, a car of A on the
  side where B enters survives 1% to 5% of the time, and on the side where B
  leaves, 45% to 61%. B's traffic is thinned as it crosses, so it shadows the far
  side of A. Height matters much less (middle 0.03 to 0.52, top 0.01 to 0.56).
  Reverse a lane and the surviving side flips.

What this asks of a model, as a reading and not a derivation:

- A sample cannot be a flat vector. It is a disc with two axes: one that
  addresses a window of neighboring samples in the other pass, and one shared
  axis of content.
- The crossing is a many-to-many meeting between a run of samples from one pass
  and a run from the other, with destruction where mixing would be and first
  come first served. Its nearest relative is an attention matrix between two
  windows, not any operation on two states.
- It is not symmetric. Which lane runs which way changes what survives.

### What the cars and samples are

Settled with the author of the picture (2026-11-28), the last two loosely:

- **A car is an activation, sitting at its own value.** Its place on the disc is
  its direction and magnitude. Two neighboring hidden dimensions make one car.
- **A sample is a step of depth.** Lane A is the last few laps. Lane B is the
  same few laps from half a loop earlier.
- **A token is a lane of the highway.** Not settled. The first version gives each
  token its own road, so a token meets only its own past.
- **Noise injected each lap is more cars joining**, at their own speeds. Not
  settled either. The first version treats noise as what makes a car fuzzy: its
  blur is how near a miss still counts as a collision.

With cars at their own values the crossing can be run on any two sets of states.
Each row is the share of lane A left afterward. Blur is the car's fuzziness as a
share of the typical gap between cars.

| Blur | Same cloud | Same cloud, features shuffled | Unrelated clouds | Shared cars | New cars | One sample out of step | Every car nudged |
|---|---|---|---|---|---|---|---|
| 1.0 | 0.00 | 0.00 | 0.12 | 0.11 | 0.21 | 0.11 | 0.01 |
| 0.5 | 0.00 | 0.00 | 0.32 | 0.07 | 0.50 | 0.32 | 0.02 |
| 0.25 | 0.00 | 0.00 | 0.61 | 0.03 | 0.78 | 0.66 | 0.06 |
| 0.1 | 0.00 | 0.00 | 0.89 | 0.01 | 0.95 | 0.93 | 0.28 |
| 0.03 | 0.00 | 0.00 | 0.99 | 0.00 | 1.00 | 0.99 | 0.82 |

"Shared" and "new": lane A is lane B plus 16 extra cars per sample, scored
apart. "Nudged": every car moved by a tenth of the typical gap.

What this says the crossing does:

- **It compares two clouds of values, not two vectors.** Reorder which feature
  holds which value and nothing changes: everything still cancels. Plain
  subtraction calls that same reordering a change of 1.44 times the state's
  size. This is the clearest line between the crossing and everything in
  section 4.
- **What is the same on both lanes is destroyed. What is new drives on.** At a
  blur of 0.1, 1% of the shared cars are left and 95% of the new ones.
- **A state that stops changing destroys itself.** Same cloud on both lanes
  leaves 0.00 at every blur. A loop with this crossing cannot rest at a fixed
  point, because the fixed point is exactly what gets annihilated. That is the
  "unstable at rest" of section 2, arrived at from the other direction, and here
  it is built in instead of trained in.
- **Only the exact half-lap counts.** The same cloud one sample out of step
  survives like an unrelated one.
- **The blur is the dial, and it is the noise.** Fuzzy cars (blur 1.0) jam the
  road: even unrelated clouds lose 88%. Sharp cars (0.03) collide only on exact
  coincidence, and a tenth-of-a-gap nudge already counts as new. So the noise
  level decides how different something must be to count as news. Between 0.1
  and 0.25 the crossing separates shared from new and still forgives small
  moves.

Four more searches (activations as a point cloud with matched points cancelled,
transport matching between iterates with the unmatched part passed on,
annihilation processes as a layer, windows of iterates attending to windows of
earlier iterates) found nothing like it. The nearest are attention over a window
of earlier depth outputs (*ARLoop*, *InfiLoop*), which add and blend. Nothing
found destroys, and nothing found matches by value regardless of feature.

### Collisions with consequences

Raised after the first trained test (section 8) showed that destroying cars at
random does as well as the crossing: a collision that leaves only a zero carries
no information forward, so which cars collided cannot matter. In physics nothing
is destroyed in a collision. It is converted and redirected. Each of these keeps
the crossing's choice of which cars meet and changes what the meeting does:

| What a collision does | In physics | In the loop | Status |
|---|---|---|---|
| Heat | Ordered motion becomes random motion, energy conserved | What a car loses becomes noise of the same energy on that car, and no other noise is injected. The loop makes its own noise where it repeats itself. This also gives the rule for the noise level that section 6 lists as not found: conservation sets it | Run: worse than destruction, 1 of 6 seeds solve (section 8) |
| Scatter | Direction changes, magnitude kept | A car that collides is turned by up to a quarter turn, so its across component moves into height, the axis both lanes share | Run: 3 of 6, no better than destruction |
| Spill | Heat conduction, products spreading | What one token's lane loses is deposited in the lanes on either side | Run: 4 of 6, level with destruction |
| Stick | A perfectly inelastic collision: the two move on together, the energy of their relative motion becomes heat | Colliding cars move to their common value, plus heat | Not built |
| Fragment | A crash breaks a car into pieces, a particle collision produces a shower, and the pieces go on to collide again | Two cars are two-dimensional, so the natural product of their meeting is a 2 by 2 matrix (the outer product of the two). That is a fast-weight write made only at collisions. Later rounds are computed through those small matrices, and the pieces, being smaller, have their own later collisions | Not built. Needs a task that needs memory |
| Stable geometry | Annihilating species segregate into domains, traffic forms stop-and-go waves | Seen already: the trained crossing settles into a four-lap rhythm | Observed (section 8) |

Every one of these needs the same control the first test lacked at the start:
the same effect applied to cars chosen at random, at the same rate.

The fragment version cannot show anything on prefix sums, which needs no memory.
The associative recall task in `tools/probe_recall.py` (find a value by its key)
is the place to try it: fast weights written at collisions are a memory of what
has already been seen, and the survivors are what is new, which is the write
signal Titans-style memory uses. The earlier finding here that only a causal
rank works as a write gate applies and has to be checked against.

### A learned road

Raised after the first trained tests: the crossing's geometry does not have to be
fixed. Two cars meet when, as both lanes move, they pass within a blur of each
other. Worked out, nearly every way of bending the road comes down to one learned
quantity, the velocity of one lane relative to the other, as an arrow with three
numbers. Its direction decides which cars meet and its length decides the order.

| The road | What is learned |
|---|---|
| 70 in one direction, 45 in the other | The speed of each lane: the first two numbers of the arrow |
| Lane switching | A sideways drift for each lane, which tilts the arrow |
| Crossing at an angle that is not square | The arrow's direction in the flat plane |
| A road that is not flat | The arrow's third number. Cars at different heights can then meet |
| Faster on the left | Speed that depends on a car's place across the lane, and a speed per car |
| A lopsided figure-eight | How many laps back the other lane is. A whole number, so not learned smoothly |
| Many crossings | Several crossings at different lags, each with its own arrow and its own blur, so training can switch one off by shrinking its blur |

At its starting values (one lane east, one north, same speed, flat) this is the
fixed crossing. Built as the `learned` and `many` arms of
`tools/probe_crossing_toy.py`. Results are in section 8.

One consequence worth knowing before reading them: with the two lanes at equal
speed, a state that has not changed meets itself exactly and is destroyed
entirely. Make the speeds unequal and a resting state meets itself only near the
middle of the disc, so it loses a part and keeps the rest.

---

## 6. What looks open

**1. Halting calibrated by the injected noise.** With noise added every lap, the
change between two laps never reaches zero. It bottoms out at a level set by the
noise, and that level can be measured directly: apply two noise draws to the same
state and take the KL between the results. Exit when a position's lap-to-lap KL
reaches that floor, since below it only noise is moving the state. This is the
discrepancy principle (stop when the remainder equals the noise) applied to
recurrent depth. It would replace the slow average of first-refinement KL that
`kl_log_reinject` uses as its scale, which is the third revision of that
threshold. Not found in the literature. Small, and it addresses a problem this
repo has documented.

**2. Noise tolerance as a measure of what the weights hold.** Toy B predicts a
threshold: a pattern held with gain `g` survives noise up to `s^2 = g^2 - 1`. So
the noise level at which a trained loop's prediction falls apart should be higher
for text the model knows well than for text it does not. If that holds, it is a
per-input reading of stored structure that needs no labels. If tolerance is the
same for every input, the idea has no handle on this model. Not found as a
measurement.

**3. A loop trained to be expansive, with noise as the stabilizer and a rule for
the noise level.** The actual proposal. The theory behind it is for random
networks, the trained-loop literature points the other way, and gradients through
an expansive loop are hard. *Rotate the Loop* is the natural vehicle (let some
magnitudes exceed 1). This is a real project with real risk, and items 1 and 2
are what decide whether to start it.

**4. The crossing (section 5).** The strongest candidate of the four, in two
forms. Collapsed to one meeting of whole states, it is a known algorithm with a
proven gain in the linear case. Taken as drawn, car by car across a region, it
is an operation on clouds of values that nothing found in the literature
resembles, and it makes a loop unable to rest. The second is the idea. It has a
gate that needs no training (section 7, test 3).

The width that shrinks with depth is not on this list. It already exists as
Mixture-of-Widths Phase 0 (`praxis/width/`, golden stride included). One tidy
fact for that note: if width shrinks by `1/phi` per lap and cost goes as width
squared, infinite depth costs exactly `phi` laps.

---

## 7. Tests, cheapest first

**0. Noise tolerance by input. No training.** On a checkpoint trained with
`kl_log_reinject`: (a) change the seed of the initial noise and measure how far
final states and bits per byte move, which reads how contractive the loop is;
(b) add fresh noise to the normalized state at every lap at a few levels and
record where bits per byte degrades, split by kind of input. **Stop here if the
level at which prediction degrades does not differ across kinds of input by more
than it differs across noise seeds.** That outcome means the loop is a plain
contraction with nothing for noise to grip. Which runs used `kl_log_reinject` was
not checked.

**1. One fork with noise at every lap and floor-calibrated halting.** A sibling
of `kl_log_reinject`, read against its parent inside the run. Expect a small cost
in bits per byte, since noise hurts likelihood and Geiping's remark says so.
Reads: whether exits spread across depths by input, and whether a deeper budget
pays. The noise level must come from a constraint and not from a learned scalar,
because a learned scale under cross-entropy goes to zero, the same way
`memory_write` did in abstractinator-d. Test 0's tolerance curve says what level
is survivable. **Kill it if exits still collapse to one depth.**

**2. Push the loop expansive.** Only if test 1 shows exits that depend on the
input. Rotation blocks with free magnitudes, noise level held by dual ascent on
the measured gain per lap.

**3. The crossing, car by car.** Independent of tests 1 and 2, and the one to run
if only one is run. It has a gate that needs no training, then one fork.

*Gate: do the model's own laps collide?* Record the loop states of a
`kl_log_reinject` checkpoint, lap by lap, on held-out text. Run `annihilate`
from `tools/probe_tube_crossing.py` between each window of laps and the window
half a loop before it, per token. Run it again with lane B taken from a
different token as the control. Read the share destroyed by lap, at blurs of 0.1
and 0.25. **Stop here if a token's own earlier laps destroy no more than a
stranger's do.** That would mean the loop's states never come near each other as
clouds, and the crossing would have nothing to act on. The expected result is
the opposite: a loop that contracts should collide with itself more and more as
it settles.

*The fork.* A sibling of `kl_log_reinject`, which already starts the loop from
noise, re-reads the input every lap, and normalizes the state (`inject` and
`settle` in `praxis/decoders/sequential.py` are the hooks). One thing changes:
what is carried from one lap to the next goes through the crossing first.

- **Cars.** Neighboring pairs of hidden dimensions, read as (across, height),
  inside a disc of radius 3. That is the bound the profile already uses for its
  starting noise.
- **Lanes.** Lane A is the last `W` laps, lane B the `W` laps half a loop before
  them, per token. The `W` samples span the disc's diameter, so one lap of depth
  is worth `6 / W` across. Smallest version with any extent: `W = 2`, half a
  loop of 2 laps, active from the fourth lap on.
- **Order.** Encounters are worked through earliest first. What a car loses in
  one encounter is not there for the next, in this lap or any later one: the
  stored laps stay thinned.
- **Blur and noise are one number.** Noise of that size is added to the state
  every lap, and the same size is the car's blur. It is set from the hidden
  size (a share of the typical gap between cars, which is
  `3 sqrt(pi) / (2 sqrt(K))` for `K` cars), not tuned per run. The table in
  section 5 says the share has to sit between 0.1 and 0.25.
- **What goes on.** Each car scaled by what is left of it. A destroyed car is at
  the center of the disc, which is zero. The block's answer before the crossing
  is what the readout and the halting rule see, exactly as in the parent, so
  halting is untouched.
- **Cost.** `(W K)^2` pair tests per token per lap. At a hidden size of 256 that
  is about 65,000, on the order of one small attention head.

Reads, all inside the run against its parent:

- the share of cars left after each crossing, by lap. Between 0.3 and 0.9 is a
  working road. Near 0 is a jam. Near 1 means the model has learned to keep its
  lanes apart, which is the crossing being routed around, as `memory_write` was;
- the share destroyed as a position nears its exit (a settling state should
  destroy itself);
- which side of the disc survives (the picture predicts a shadow on the side
  where the other lane leaves);
- how early in the crossing the destruction happens;
- whether exit depth spreads by input, and bits per byte.

One check on the operator before any run: shuffle the features of one lane and
confirm the result does not change.

**Kill it if the share left sits at 1 or at 0 after training, or if bits per
byte is worse with exits unchanged.**

Left out of the first version, each a departure from the picture worth a later
look: noise as extra cars with their own speeds, tokens as lanes that cross
other tokens' lanes (a grid of token pairs, which is attention that destroys),
and the two other readings in section 5. The collapsed crossing of toy C
(overlap removal) is the comparison to run if this one shows something, since it
tells whether the extent matters.

A task where depth matters is needed for tests 2 and 3 to mean much, and broad
text is the weakest place to look. The world in [wake_sleep.md](wake_sleep.md)
step 0 is the right one.

---

## 8. Preliminary results

Run on 2026-11-28. Two parts: an existing checkpoint, which could only answer
part of the question, and a small loop trained for the purpose.

### An existing checkpoint (`tools/probe_loop_laps.py`)

Run `eff2e5832`: abstractinator-v, 3.9M parameters, 18 laps, `kl_log_reinject`,
about 20,000 steps. It is one of two checkpoints on disk trained with that loop,
both from the same line. Today's code cannot load it, so the probe exports the
source tree of the run's own commit and builds the model there. Six tensors (a
gate in the byte decoder) were not in the checkpoint. Its loss on fresh text is
4.5 to 5.5 against a logged validation loss of 5.45, so the model is working.
Four kinds of input: license prose, Python code, this repo's notes written after
the run, and random characters.

| Reading | Result |
|---|---|
| How far the state moves per lap, as a share of its size | 0.37, then 0.02, then 0.002 to 0.018 for the rest. The same to three decimals for every kind of input |
| Two different starting noises | 5% apart after lap 1, 0.2% after lap 2, identical from lap 3 |
| How much of the final state is the same at every position of every input | 99.8%. Two unrelated positions differ by 5% of the state's size |
| Where the model's own halting exits | Every position, at lap 3 |
| Noise at every lap, up to 3 times the state's size | Loss rises by at most 0.05 on 4.5, for every kind |
| The crossing, own laps against a stranger's (blur 0.1) | Own: 0.49 destroyed at lap 4, 0.93 at lap 5, 0.97 to 0.98 after. Stranger: 0.24, then 0.38 |
| The same at blur 0.25 | Own 0.68, then 0.98 to 0.99. Stranger 0.57, then 0.75 |

What it settles:

- **The gate passes by its own rule.** A token's own laps destroy each other far
  more than a stranger's do.
- **A state that stops changing destroys itself, on real states.** This loop is
  still by its third lap, and from the fifth on the crossing would remove 97% to
  99% of what it carries.

What it cannot settle:

- **Whether any of that helps.** In this checkpoint the loop's state is one
  constant vector with a 5% ripple on it, and the predictions do not depend on
  it: noise three times its size changes nothing. This is the trunk bypass
  already known in this line. So test 0's question (does noise tolerance vary by
  input) has no answer here either. Tolerance is unlimited for everything.
- No checkpoint on disk has a loop that both uses `kl_log_reinject` and matters
  to the output. The question needs a loop trained for it.

### A small loop trained for the purpose (`tools/probe_crossing_toy.py`)

The task is prefix sums: read a string of bits and write, at every position, the
parity of the bits so far. It is the standard small test for loops that re-read
their input. A loop is trained on 24-bit strings with 12 laps and then asked to
solve longer strings by running more laps of the same weights. The loop is a
small convolutional block, 19,000 weights, 32 channels (16 cars per position),
started from noise, re-reading the input every lap, trained by backprop through
all 12 laps. Every arm gets the same noise each lap. Arms differ only in how the
state is carried from one lap to the next.

"Solves" below means every bit right on at least 98% of strings at the longest
length tested: 96 bits for seeds 0 to 2, 192 bits for the rest. The three main
arms have 36 seeds each, the others 3 to 12.

**The crossing against the plain loop and its controls.**

| How the state is carried | Seeds that solve | Learns the training length |
|---|---|---|
| Plain: as it is | 6 of 36 | 0.96 |
| Crossing, as drawn (two laps meet two laps) | 25 of 36 | 0.90 |
| Crossing with no extent (one lap meets one lap) | 7 of 12 | 0.87 |
| Cars destroyed at random, at the crossing's rate | 22 of 36 | 0.82 |
| Plain subtraction of the state two laps back | 0 of 3 | 0.67 |

- **Thinning what the loop carries changes what it can do.** The plain loop
  learns the training length and then either fails on longer strings or falls
  apart when run for more laps (0.92 at 12 laps, 0.68 at 192). A crossing seed
  that solves does so at eight times the training length with no errors, and
  more laps never make it worse.
- **The crossing beats the plain loop** (25 of 36 against 6 of 36, far beyond
  chance).
- **It does not beat random destruction** (25 against 22 of 36). At 12 seeds the
  crossing led 8 to 5 and random destruction looked harder to train. Both
  differences were seed noise and closed with 24 more seeds.
- **Extent shows no effect** (8 against 7 of the first 12).
- **Subtraction fails.** The crossing is not behaving like a difference.
- **The loop does not rest, as predicted.** A trained crossing settles into a
  rhythm four laps long: about 36% of cars left on two laps, 76% on the next two.
- **Seeds are all or nothing.** A thinning arm either finds the solution that
  extrapolates perfectly or trains badly.

**Collisions with consequences** (six seeds each, same count):

| What a collision does | Crossing chooses the cars | Random cars |
|---|---|---|
| Destroy | 25 of 36 | 22 of 36 |
| Spill to the neighboring positions | 4 of 6 | 3 of 6 |
| Scatter (up to a quarter turn) | 3 of 6 | 2 of 6 |
| Heat (what is lost becomes noise of the same energy) | 1 of 6 | 0 of 6 |

None beat plain destruction. Heat is clearly worse: about 80% of cars are being
randomized on two laps of every four, which is too much noise to train through.
The crossing is ahead of random cars by a seed or a few in every row, 33 of 54
against 27 of 54 in all, which is well within chance. Prefix sums
needs no memory and passes nothing between positions that the convolution does
not already pass, so it may be the wrong place to see a consequence matter.

**How the loop is trained** (six seeds each unless noted):

| Gradient | Plain loop solves | Crossing solves | Note |
|---|---|---|---|
| Through all 12 laps | 6 of 36 | 25 of 36 | |
| Cut every three laps | 2 of 6 | 1 of 6 | |
| Cut at every lap | 0 of 6 | 0 of 6 | Crossing still gets partway: 0.94, 0.44, 0.25, 0.24, 0.15, 0.00 on 96 bits, where the plain loop is at 0.01 or below on all six |

Each lap trained by its own loss alone makes training reliable (every seed
learns the training length) and removes the solution that extrapolates. In this
task the long chain through the laps is what finds it. A loss at every lap was
used for the cut runs. A first attempt with a loss on the late laps only did
worse.

**Wake and sleep** (`tools/probe_night_toy.py`, plain loops, six seeds):

- *A forward-only edit of a finished model.* Find the direction the state drifts
  in between lap 12 and lap 96, remove it from one of the weights that write the
  state (`W <- W - a u u^T W`), choose the weight and strength on practice
  strings of the training length, confirm on fresh ones. Three edits were kept.
  Two of them took loops that solved 26% and 7% of 96-bit strings to 99% and 95%.
  The third went from 0.00 to 0.24 on the training length at 96 laps and stayed
  at zero on longer strings. Two loops had no drift to remove. One edit was
  withdrawn because its gain was too small, and that edit had cut 96-bit strings
  from 0.93 to 0.20: a night has to test the thing that matters, and this one
  tested only the training length.
- *A test by night over backprop.* Every 50 steps the new weights are compared
  with the last kept ones on 96-bit strings at 48 laps, and the change is kept
  unless it is clearly worse. Mixed: it helped three seeds (one from 0.48 to
  0.99), hurt two, and left one alone, and it withdrew 11 to 26 of 30 nights,
  which costs training.

### Second round: is the choice used, a learned road, the edit at scale

**Is the crossing's choice of cars used?** Loops trained with the crossing, then
run differently at test time only. Share of 96-bit strings solved, for the seven
of ten loops that solved the task:

| Run at test time | The seven solved loops |
|---|---|
| As trained | 1.00 on all seven |
| What the crossing leaves, given to the wrong cars | 0.00 to 0.21 |
| The same share destroyed at random | 0.00 on all seven |
| Nothing destroyed | 0.00 to 0.89 |

The reverse does not hold. The four solved loops trained with random destruction
score 1.00 with the crossing put in its place, and three of the four still work
with nothing destroyed. So a loop trained with the crossing builds its solution
around exactly which cars survive, and a loop trained with random destruction
builds one that tolerates any choice. Both solve this task equally often. This
does not say the pattern of survivors carries useful information: a loop can
depend on the crossing's choices only because they are predictable, and learn to
keep what it needs in the cars that will survive.

**A learned road** (12 seeds with one crossing, 4 with three):

| Reading | Result |
|---|---|
| Solves the longest strings | 7 of 12 with one crossing, 2 of 4 with three. Level with the fixed crossing |
| Learns the training length | All 12 (ten at 1.00, two at 0.92 and 0.94). The fixed crossing fails to train on about a third of seeds |
| Lane speeds | In every seed one lane sped up to about 1.1 and the other slowed to about 0.9, a ratio near 1.25. Nine seeds one way, three the other |
| Drift | Moved with the speeds, by about 0.1 each, turning the arrow some 12 degrees from square |
| Slope, speed across the lane, speed per car | Small: slope 0.0 to 0.36, per-car speeds from 0.82 to 1.36 |
| Blur | Stayed at 0.10 to 0.14 from a start of 0.14. Training did not switch the crossing off |
| The four-lap rhythm | Gone. The share of cars left settles to one steady value, between 0.58 and 0.92 depending on the seed |

Training used the freedom, the same way every time: it made the lanes unequal.
That is the consequence noted in section 5. With unequal lanes a resting state
no longer destroys itself entirely, the stop-and-go rhythm disappears, and the
loop loses a steady fifth to two fifths of its cars each lap. Backprop kept the
crossing and softened it.

**The forward-only edit at scale** (36 plain loops, up to three nights each, the
night now testing strings four times the training length, counted on strings no
night saw):

| | Loops that solve 96-bit strings |
|---|---|
| Before any night | 4 of 36 |
| After one night | 14 |
| After two | 14 |
| After three | 15 |
| Control: one night with a random direction in place of the drift | 6 |

On 192-bit strings, 5 solve before and 12 after. Edits kept: 22 on the first
night, 6 on the second, 2 on the third. A random direction passes the same
keep-or-withdraw test just as often (22 kept), so that test is easy to pass. The
full repairs come from the drift direction. A few loops improved night over
night (one went 0.56, 0.70, 1.00), which is compounding, though only one more
loop crossed the line. No loop whose training had stalled was repaired.

### Third round: narrow loops, and cars that choose their road

**Narrow loops** (12 seeds each). If choosing which cars to destroy ever matters,
it should be when there are few to spare. Seeds that solve 192-bit strings:

| Cars per position | Plain | Crossing | Random destruction | Learned road |
|---|---|---|---|---|
| 16 (36 seeds for the first three) | 6 of 36 | 25 of 36 | 22 of 36 | 7 of 12 |
| 8 | 7 of 12 | 8 of 12 | 5 of 12 | 6 of 12 |
| 4 | 4 of 12 | 4 of 12 | 0 of 12 | 4 of 12 |

- **A narrow plain loop extrapolates far more often than a wide one** (7 of 12 at
  8 cars against 6 of 36 at 16). So most of what thinning buys is a limit on how
  much the loop can carry. A wide loop has room for a solution that fits the
  training length and nothing else. A narrow one, or a thinned one, does not.
- **Random destruction falls apart when cars are scarce** (0 of 12 at 4 cars) and
  the crossing does not (4 of 12, level with the plain loop). Over the two narrow
  widths the crossing solves 12 of 24 and random destruction 5 of 24, which is
  the first separation between them, at about a one-in-fifteen chance of being
  luck.
- Read with the swap test, this gives the crossing a job description: **a limit
  on what the loop carries that the loop gets to aim.** It decides what is
  dropped. Random destruction is the same limit, unaimed. With cars to spare the
  two are equal. With few, aim matters.
- The plain alternative is to make the loop narrower, which gets most of the
  benefit with no crossing at all.

**Cars that choose their road** (`routed` arm, 8 seeds). Four learned roads
through one crossing: square, one lane faster, the other lane faster, and an
overpass with so little blur that almost nothing collides. A small router reads
each car's own value and blends the four roads' numbers into that car's road.

| Reading | Result |
|---|---|
| Share of cars on each road | Square 0.21, one lane faster 0.23, the other 0.22, overpass 0.33. Nearly the same in every seed |
| The roads | Stayed apart. The two tilted roads moved further from each other (speeds 1.16 and 0.86 on one, 0.93 and 1.09 on the other) and the overpass kept its blur |
| Share of cars left each lap | Steady, 0.81 to 0.92 |
| Learns the training length | All 8 (six at 0.99 or better) |
| Solves the longest strings | 3 of 8, a fourth at 0.91 |

The cars do not collapse onto one best route. All four roads stay in use and a
third of the cars take the overpass. It does not raise the solve rate here, and
by destroying less it moves the loop back toward the plain one.

### Fourth round: other routes, a learned gate, and several seeds at once

**Two more ways for cars to choose.** Same four roads as above.

| Arm | What chooses | Learn the training length | Solve the longest strings |
|---|---|---|---|
| `routed` | each car blends the four roads | 6 of 8 | 3 of 8 |
| `picked` | each car takes one road outright | 5 of 8 | 3 of 8. The overpass takes 55 to 89% of the cars |
| `traffic` | each car's blend also reads its neighbors | 18 of 24 | 15 of 24 |
| `gate` | no crossing: a learned gate scales each car | 21 of 24 | 6 of 24 |

- Forced to pick one road, most cars pick the one where nothing collides. Given
  the choice, the loop opts out of the crossing.
- Routing that reads the neighbors solves 15 of 24, level with the fixed crossing
  (25 of 36) and with random destruction (22 of 36). No gain.
- **A learned gate with no crossing solves 6 of 24, the plain loop's rate.** A
  loop that may learn what to drop learns to drop nothing useful for
  extrapolation. What helps is a limit the loop cannot train its way out of.

**Several seeds at once** (`tools/probe_ensemble_toy.py`, 12 members per arm,
192-bit strings at 192 laps). The outcome is all or nothing per seed, so can a
group stand in for a lucky one?

| | Plain | Random destruction | Crossing |
|---|---|---|---|
| Members that solve alone | 1 of 12 | 5 of 12 | 9 of 12 |
| Majority vote of all 12 | 0.18 | 0.05 | 1.00 |
| Random groups of 3 / 5 / 7 that solve by vote | 2% / 0% / 0% | 42% / 15% / 12% | 82% / 95% / 100% |
| Outputs averaged, all 12 | 0.28 | 1.00 | 1.00 |
| Keep the member best on 96-bit strings | 1.00 | 1.00 | 1.00 |
| Weights averaged, all 12 | 0.00 | 0.00 | 0.00 |
| Weights averaged, the two best | 0.00 | 0.00 | 0.00 |

- **A vote only helps when most members already solve.** It makes the crossing
  reliable (seven members always solve together) and makes the other two worse
  than their best member.
- **Averaging outputs rescues random destruction** (1.00 with 5 of 12 solving,
  where the vote gives 0.05). Its failed members are unsure, near a coin flip at
  every bit, so the sure ones carry the average. The plain loop's failed members
  are sure and wrong, so nothing rescues it.
- **Keeping the member that does best on longer strings works in every arm**, as
  long as one member solves. This is the night test of
  [wake_sleep.md](wake_sleep.md) run across seeds, and it is the cheap answer to
  seed dependence: train several, test each on strings longer than it trained
  on, keep one.
- **Averaging the weights of separately trained seeds gives nothing**, even for
  two members that each score 1.00. Two seeds arrange their cars differently, so
  the average is a scramble. Blending weights needs members that were trained
  together or share a start.

**Picking a member without answers.** Two readings on 96-bit strings that need
no labels: how sure a member is of its bits, and how settled it is (the share of
strings whose answers do not change when the laps are doubled from 96 to 192).

| | Members that solve | Other members |
|---|---|---|
| Settled, plain | 1.00 | 0.96 and 0.79 for the two near misses (0.94 and 0.69 solved), the rest 0.00 to 0.43 |
| Settled, random destruction | 1.00, all seven | 0.00 to 0.19 |
| Settled, crossing | 1.00, all nine | 0.95 for the near miss (0.96 solved), 0.19 and 0.05 |
| Sure, plain | 1.00 | 0.72 to 1.00. Failed members are sure and wrong |
| Sure, random destruction | 1.00 | 0.32 to 0.76 |

- **The most settled member solves in all three arms**, and the settled reading
  tracks the share of strings solved across all 36 members. A loop that has the
  procedure gives the same answer however long it runs. One that fitted the
  training length keeps changing its mind.
- This is a night test that needs no scored world, which is the piece
  [wake_sleep.md](wake_sleep.md) was missing. The caveat is that a loop could be
  settled and wrong (a constant output would pass). None was here.

**Where the luck comes from** (`--test start`). Six starting weights, each
trained four times on different strings and noise, the same four for every
start. Share of 192-bit strings solved:

| Start | Plain, four orders | Crossing, four orders |
|---|---|---|
| 0 | 0.82 0.00 0.00 0.99 | 1.00 1.00 0.00 0.00 |
| 1 | 0.98 0.11 0.05 0.00 | 0.00 1.00 1.00 1.00 |
| 2 | 0.98 0.00 0.00 0.92 | 1.00 1.00 1.00 1.00 |
| 3 | 0.12 0.12 0.46 0.00 | 1.00 1.00 0.00 0.02 |
| 4 | 1.00 0.00 0.00 0.00 | 0.00 0.02 0.02 1.00 |
| 5 | 0.01 0.12 0.01 0.09 | 0.03 0.00 0.00 0.08 |

- **The starting weights do not decide the outcome.** Only two of the twelve
  rows are all one fate. Two crossing loops with the same start share a fate 61%
  of the time, against 47% for two loops with nothing in common and 43% for two
  with the same strings. For the plain loop all three are the same (75 to 78%).
- The same seed run twice does not repeat either: on a rerun of the ensemble,
  two random-destruction members went from 0.00 to 1.00. The only difference is
  rounding inside the graphics card.
- So this is not an initialization problem, and a better way to set the starting
  weights is unlikely to fix it. The outcome is settled along the way, by
  differences as small as rounding. What changes the odds is the design (thinning
  takes a seed from about one in six to about two in three), and what removes
  the luck is selection after the fact.
- The four children of one start, blended, score 0.00 in all twelve rows.
  Sharing a start is not enough to make weights blend.

**When the outcome is decided** (`--test start --fork N`, crossing, 8 starts with
4 children each). The children now share the first N of 1500 steps and differ
after that.

| Shared steps | Starts where all four children solve | None solve | Mixed | Same fate, same start | Same fate, unrelated | Blends that solve |
|---|---|---|---|---|---|---|
| 0 (6 starts) | 1 | 1 | 4 | 61% | 47% | 0 of 6 |
| 500 | 4 | 4 | 0 | 100% | 43% | 4 of 8 |
| 1000 | 5 | 3 | 0 | 100% | 46% | 5 of 8 |

- **The outcome is decided in the first third of training.** After 500 shared
  steps, different strings and different noise never change it: all 16 rows are
  one fate.
- **From there the weights blend.** The average of four children scores 1.00
  whenever the children do. So blending an ensemble works for loops that share
  their early training, and fails for loops that do not. It also buys nothing:
  the children already agree.
- **It can be read as early as it is decided** (`--test early`, 24 crossing
  loops read six times during training on 96-bit strings). 15 end up solving.
  Ranking the members at step 500 and taking the top 15 finds all 15, with
  answers (share of strings solved) and without (share whose answers do not
  change when the laps are doubled). At step 250 it finds 13 and 12. Every
  member at 1.00 by step 500 ends at 1.00. One late member reached 1.00 at step
  1250 and ended at 0.85.
- Both are known behavior of small networks (an early period after which the
  result is stable to the noise of training, and weights that can be averaged
  from then on: Frankle et al. 2020). What is specific here is that the thing
  decided early is whether the loop extrapolates.

**Restarting instead of hoping** (`--test restart`, 12 trials per arm). Train a
third of the way, keep the loop only if at least 90% of 96-bit strings get the
same answers at 96 and 192 laps, otherwise throw it away and try a new seed (up
to 12). No answers are used.

| | Trials that solve | Steps per trial | Tries | Loops that passed the check and solve |
|---|---|---|---|---|
| Crossing | 12 of 12 | 1917 | 1.8 (8 passed on the first) | 12 of 12 |
| Plain | 5 of 12, a sixth at 0.97 | 5750 | 9.5 (none on the first) | 5 of 6 |

- **With a check and a restart, the crossing loop solves every time**, for about
  a quarter more steps than one run. The seed stops mattering.
- The plain loop goes from about one seed in six to five trials in twelve, at
  nearly four times the steps. Only about one plain seed in fourteen is settled
  by step 500, so six trials ran out of tries.
- Thinning is what makes the restart cheap. It does not remove the luck. It
  raises the odds enough that a second or third try almost always lands.

**A narrow loop with a bank of experts** (`--bank 16`, 12 seeds). The user's
question: if what helps is a limit on what the loop carries, give it few cars but
many blocks, blended per string so that none can be ignored (SMEAR). Each expert
is a full copy of the block; a router reads the carried state and blends their
weights. Trained for the same 1500 steps:

| | Learn 24 bits | Solve 192 bits | One block, same width |
|---|---|---|---|
| 4 cars, plain | 2 | 2 | 4 solve |
| 4 cars, crossing | 1 | 0 | 4 solve |
| 4 cars, random destruction | 0 | 0 | 0 solve |
| 8 cars, plain | 5 | 0 | 7 solve |
| 8 cars, crossing | 4 | 4 | 8 solve |
| 8 cars, random destruction | 2 | 2 | 5 solve |

- Worse everywhere at this budget, mostly because fewer seeds learn even the
  training length. Most bank seeds end with a loss of 0.1 to 0.5: sixteen times
  the block weights, the same number of steps.
- With thinning, every bank seed that learned the training length also solved the
  longest strings (4 of 4 with the crossing, 2 of 2 with random destruction, at
  8 cars). The plain bank learned it five times and never extrapolated. More
  blocks give a plain loop more ways to fit the training length only.
- How evenly the experts are used was first read at lap 192 of the longest
  strings, where a drifting state saturates the router, so those numbers are not
  reported. The tool now reads it at the training length.

The same at three times the steps (8 cars, 4500 steps, 12 seeds):

| | Bank: learn 24 bits | Bank: solve 192 bits | One block: learn | One block: solve |
|---|---|---|---|---|
| Plain | 9 | 5 | 10 | 8 |
| Crossing | 4 | 3 | 9 | 7 |

- The short budget was part of the bank's problem (the plain bank went from 0
  solving to 5), but it stays behind one block in every comparison run: two
  widths, two budgets, two precisions.
- Tripling the steps does nothing for one block (8 and 7 solve, against 7 and 8
  at 1500 steps), which fits an outcome decided early.
- **The bank does not route.** Read at the training length, a string's largest
  expert weight equals the bank-wide largest share in every seed (0.18 to 0.90):
  every string, at every lap, gets the same blend. Between 1 and 16 experts
  carry more than 1% of it, and that number does not predict solving. So the
  bank is one block written with sixteen times the weights, which is harder to
  train and no more able.
- That is what the task allows. Prefix sums is one procedure, so there is
  nothing to route between. This toy cannot say whether a bank of experts helps
  a narrow loop that has several things to do.

**Float64** (4 cars, 12 seeds). One block: plain 6 solve (4 in float32), crossing
3 (4). With the bank: plain 1 (2), crossing 2 (0). No difference beyond seed
noise. Precision does not steady the outcome, which fits the finding above: a
smaller rounding error is still a difference, and training amplifies it.

### Fifth round: tasks where a destroyed car is a loss, and real text

`tools/probe_memory_toy.py`, `tools/probe_text_toy.py`. On prefix sums the loop
re-reads its input every lap, so whatever is destroyed can be rebuilt. That is
the kindest case for destruction. This round takes the re-reading away, checks
whether variety in training does what thinning does, and runs the loop on text.

**A stream** (`--task toggle`). Every lap a few positions get a pulse, and every
position reports whether it has had an odd number of pulses so far. Nothing is
shown twice, so the answer has to be carried. Trained on 24 positions at 12
laps. Mean share of strings with every position right, 12 seeds:

| | 8 cars: 12 laps | 8 cars: 192 laps | 4 cars: 12 laps | 4 cars: 192 laps |
|---|---|---|---|---|
| Plain | 0.66 | 0.39 | 0.26 | 0.06 |
| Learned road | 0.61 | 0.30 | 0.25 | 0.07 |
| Crossing | 0.43 | 0.11 | 0.10 | 0.02 |
| Random destruction | 0.22 | 0.00 | 0.01 | 0.00 |

- Destruction costs here, in the order one would guess. The plain loop is ahead
  of the crossing (permutation test on the means, two-sided: p = 0.14 at 12 laps
  and 0.005 at 192, 8 cars).
- The crossing is ahead of random destruction at the same rate (p = 0.08 and
  0.001 at 8 cars, 0.035 at 12 laps with 4 cars). This is the first task where
  the two part ways: aimed destruction loses less than unaimed. It still loses.
- The learned road ends level with the plain loop by leaving 95% of the cars (8
  cars) and 85% (4 cars). Where the crossing hurts and training can remove it,
  training removes it.
- More seeds at 8 cars confirm the order (12 and 192 laps): plain 0.70 and 0.46
  over 28 seeds, crossing 0.46 and 0.11 over 36, random destruction 0.21 and
  0.00 over 36. Plain against crossing: p = 0.006 and below 0.001.

**What a collision does, on the stream** (8 cars, crossing arm, 12 seeds unless
noted; `--effect`). These came from asking what happens if a car is transformed
by the car it hits, or leaves wreckage behind, in place of being destroyed:

| Effect | 12 laps | 192 laps | What training did with it |
|---|---|---|---|
| Multiply by the other car (15 seeds) | 0.78 | 0.50 | |
| Plain loop, no crossing (28 seeds) | 0.70 | 0.46 | |
| Multiply, cars chosen at random | 0.65 | 0.11 | |
| Destroy (36 seeds) | 0.46 | 0.11 | |
| Wreckage that blocks later cars | 0.45 | 0.08 | blocking 0.5 to 0.25-0.34, decay 0.7 to 0.46-0.56 |
| Scatter | 0.39 | 0.21 | |
| Subtract the other car | 0.38 | 0.10 | |
| 2x2 matrices (fast weights) | 0.22 | 0.03 | gain 0.5 to 0.05-0.09 |

- Multiplying is the only effect that recovers what destruction costs (against
  destroy: p = 0.003 and below 0.001). It ends level with the plain loop, not
  ahead of it (p = 0.46 and 0.63).
- The collision rule matters to it. With cars chosen at random at the same rate,
  and each multiplied by its own value two laps earlier, the loop does as well
  at the trained laps and falls to destruction's level by 192 (0.11 against
  0.50, p below 0.001).
- The task flatters it. The answer is a parity, and multiplying complex numbers
  adds their angles, which is the operation a parity needs. On FineWeb the one
  seed finished gave 2.835 bits per byte at the trained laps, inside the
  destroying crossing's range (2.813 to 2.873) and far from the plain loop's
  (2.684 to 2.709).
- Subtracting and wreckage are destruction again. Training turned the wreckage
  down in every seed, as it turned the matrices down. The wreckage here only
  blocks. A loop that could read it as an input was not tried.
- Stopped on 2026-11-30 to free the GPU, unfinished: multiply seeds 15 to 35,
  plain seeds 28 to 35, and two more seeds plus the random control of multiply
  on FineWeb. Logs are in `build/probe_logs/`.

**Shown once** (`--task once --show 6 --steps 3000`): prefix sums with the string
shown for the first six laps only (with one or two laps no arm learned it). 16
cars, 12 seeds, mean share right at the training size and on 192 bits: plain
0.79 and 0.00, learned road 0.79 and 0.00 (76% of cars left), crossing 0.52 and
0.07, random destruction 0.09 and 0.00. Nothing extrapolates: one crossing seed
of twelve reaches 0.79 on the longest strings and no other loop of any arm gets
past 0.01. The order at the training size is the stream's again, with the
crossing far ahead of random destruction (p = 0.001) and behind the plain loop
(p = 0.07).

**Variety in training** (`--task prefix --mixed`): the original task, trained on
strings of 8 to 24 bits with a spread of laps in place of one length. 12 seeds,
solving 192 bits: plain 6, crossing 8, random destruction 4. At one length the
same loops gave 6, 25 and 22 of 36. So variety takes the plain loop from one
seed in six to one in two, and most of the crossing's lead on this task was
standing in for it. The strings were new at every step in both cases: the plain
loop was never memorizing strings, it was fitting one length.

**Real text** (`tools/probe_text_toy.py`). The same loop with its convolutions
swapped for one causal transformer block (99k weights, 32 cars per position),
predicting the next byte of FineWeb, trained at 8 laps for 4000 steps. Bits per
byte on held-out text, mean of 3 seeds (lower is better):

| | 4 laps | 8 laps | 16 laps | 32 laps | cars left |
|---|---|---|---|---|---|
| Plain | 2.788 | 2.698 | 2.700 | 2.701 | all |
| Random destruction | 2.780 | 2.767 | 2.768 | 2.768 | 0.63 to 0.69 |
| Crossing | 2.915 | 2.845 | 2.844 | 2.845 | 0.63 to 0.70 |
| Learned road | 2.967 | 2.892 | 2.893 | 2.894 | 0.99 |

- The plain loop is best, and the three seeds of each arm do not overlap with it
  (plain 2.684 to 2.709, random 2.759 to 2.779, crossing 2.813 to 2.873).
- No arm changes past the trained number of laps, in either direction. The plain
  loop does not overthink on text, so the one thing thinning fixed on prefix
  sums is not there to fix.
- Here the crossing is behind random destruction at the same rate, the reverse
  of the stream.
- The learned road turns the crossing off (99% of cars left) and still ends
  last. That is not explained: by the end it carries nearly what the plain loop
  carries. It starts as the full crossing and spends training leaving it, and it
  trains through the crossing's arithmetic. One budget, three seeds.
- The crossing arms take eight times as long and eleven times the memory.

### Where this leaves the idea

- **Found:** a loop that is not allowed to carry everything forward extrapolates
  far past its training, and does not degrade with more laps. Four times as many
  seeds solve the longest strings as with the plain loop.
- **Not found:** any advantage from the crossing's own rule (which cars meet, in
  what order, across a region). At 36 seeds each, the crossing and destroying
  cars at random solve equally often. Extent shows nothing, and no consequence
  of a collision improved on destruction. Dropping part of a recurrent state to
  help it generalize is an old idea.
- **Found since:** the rule is used. A loop trained with the crossing fails
  completely if the same share of cars is destroyed at random in its place. So
  the crossing is not only a way of dropping state. What is still missing is a
  task where relying on its choices pays.
- **Found since:** given a learned road, training keeps the crossing, makes the
  two lanes unequal in every seed, and loses the stop-and-go rhythm. All twelve
  seeds then learn the training length.
- **Found on the side:** a tiny model can be improved by a forward-only edit that
  removes an obstacle, which [wake_sleep.md](wake_sleep.md) could only argue
  for. One such edit takes 4 solving loops of 36 to 14. The ability was in the
  weights and the drift was hiding it.
- **About backprop:** it misses the solution on a third of seeds, never sees the
  lengths that matter, and needs the collisions softened. Cutting its chain did
  not help here. Search with no gradient on the exact crossing was not run.
- **Found since, on seeds:** the outcome does not come from the starting weights.
  It is decided in the first third of training, by differences as small as
  rounding, and it can be read by then without any answers: a loop that has the
  procedure gives the same answers when its laps are doubled. Checking that and
  restarting when it fails takes the crossing loop to 12 solving trials of 12.
  A vote across seeds works only when most already solve; averaging the weights
  of separate seeds never works; float64 changes nothing.
- **Already known about seeds** (search of 2026-11-30, read as summaries only):
  tiny early differences decide the outcome and stop mattering later (Altintas
  et al., ICML 2025, arXiv:2506.13234; Ly and Gong, *Nature Machine
  Intelligence* 2026, arXiv:2510.05606, who find the basins riddled, so the
  outcome cannot be predicted from the start); seeds split into solving and
  failing on length generalization (Zhou et al. 2024, arXiv:2402.09371; Zhao et
  al. 2025, arXiv:2502.17356); the loop that extrapolates is the settled one
  (Anil et al., NeurIPS 2022, arXiv:2211.09961); per-seed forecasting of an
  ability before it appears (arXiv:2609.19000, where a label-free probe failed);
  steering a loop at inference from its own readout (arXiv:2608.24136). Not
  found in that search: the settled reading used a third of the way in to
  restart, the forward-only drift edit, and training from a hand-built solution
  or a fragment of one.
- **Not found:** any help from letting cars choose roads, from a learned gate
  (which solves at the plain loop's rate), or from a bank of sixteen experts on
  a narrow loop. The bank does not route here, because the task has one
  procedure.
- **Limits:** one task, one small convolutional loop, a softened crossing in
  three rounds, and outcomes that are all or nothing. The arms with 6 or 12
  seeds are rough: the crossing's lead over random destruction at 12 seeds was
  not real.
- **Found since, on tasks that need memory:** when the loop cannot re-read its
  input, the crossing and random destruction part ways. The crossing loses much
  less (36 seeds each on the stream, and again when the string is shown once).
  So its choice of cars is better than chance.
- **Not found:** a task where the crossing beats the plain loop it is added to.
  On the stream and on the shown-once task the plain loop is ahead, a learned
  road turns the crossing nearly off, and on FineWeb the plain loop is ahead by
  0.15 bits per byte and does not degrade with more laps, so there is nothing
  for thinning to fix. Training on a spread of lengths gives the plain loop
  most of what the crossing gave it on prefix sums.
- **Not found:** a collision effect that beats the plain loop. Multiplying a car
  by the one it hits is the only effect that recovers what destruction costs,
  and its collision rule beats a random one, but it ends level with the plain
  loop on a task made of parity and shows nothing on text (one seed).

Paused on 2026-11-30 at the user's call. As it stands the crossing has not
earned a place in a Praxis model: the one benefit that held up (extrapolating in
laps on prefix sums) is matched by random destruction, by a narrower loop and by
mixed-length training, and the costs show on every task that needs memory and
on text. What would reopen it: multiply holding a lead over the plain loop on a
task that is not parity, or wreckage and fast weights that the loop reads and
does not only suffer.

---

## 9. Caveats

- The 2026 papers were read through a fetch agent. Geiping, Zemtsov, Labovich,
  Sghaier and Schuecker were checked in the full text for the claims used here.
  Krishna and Buehlmaier were read as abstracts only. Molgedey, Rajan, Lim,
  Borgerding, Gladstone and the retrofit study rest on search summaries.
- The search could miss work under other names. "Not found" is the claim. The
  crossing in particular could exist under a name from numerical analysis that
  the searches did not use.
- The seven papers in section 5 were checked for what is projected against
  what. Oh et al. and Lv et al. were read as abstracts only.
- All three toys are linear or random. Nothing here was measured on a Praxis
  model.
- The fit between the figure-eight picture and *Rotate the Loop* is my reading
  of their parameterization, not a claim they make.

---

## Sources

Checked in full text for the claims used:

- Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning*, arXiv:2502.05171
- Zemtsov et al., *Rotate the Loop: Blockwise Conformality for Looped Transformers*, arXiv:2610.14030
- Labovich, *Stability and Generalization in Looped Transformers*, arXiv:2604.15259
- Sghaier et al., *Probabilistic Tiny Recursive Model*, arXiv:2605.19943
- Schuecker, Goedeke, Helias, *Optimal Sequence Memory in Driven Random Networks*, PRX 8, 041029 (2018), arXiv:1603.01880
- Zhang et al., *When Does Recurrence Become an Algorithm?*, arXiv:2607.20594

Checked for the crossing (section 5):

- Huang et al., *Towards Looped Models Done Right, Part II: Rethinking at Fixed Points*, arXiv:2610.06833
- Li et al., *Scaling to Tens of Thousands of Test-Time Iterations with Loop-Native Attention Residuals*, arXiv:2610.11570
- Park, Rusch, *Looped Reasoning Finishes Earlier Than You Think*, arXiv:2610.18174
- Gai et al., *Momentum Streams for Optimizer-Inspired Transformers*, arXiv:2605.24425
- Chen et al., *Training-Free Looped Transformers*, arXiv:2605.23872
- Oh et al., *Revisiting Residual Connections: Orthogonal Updates for Stable and Efficient Deep Networks*, arXiv:2505.11881 (abstract)
- Lv et al., *More Expressive Attention with Negative Weights*, arXiv:2411.07176 (abstract)

Abstract only:

- Krishna et al., *When Recursive Models Finish Computing*, arXiv:2609.26487
- Buehlmaier, *Spectral Margins and Memory Routing in Looped Transformers*, arXiv:2607.10681

From memory, not rechecked:

- Frankle, Dziugaite, Roy, Carbin, *Linear Mode Connectivity and the Lottery Ticket Hypothesis*, ICML 2020, arXiv:1912.05671

From search summaries:

- Molgedey, Schuchhardt, Schuster, *Suppressing chaos in neural networks by noise*, PRL 69, 3717 (1992)
- Rajan, Abbott, Sompolinsky, *Stimulus-dependent suppression of chaos in recurrent neural networks*, PRE 82 (2010), arXiv:0912.3513
- Lim et al., *Noisy Recurrent Neural Networks*, NeurIPS 2021, arXiv:2102.04877
- Borgerding, Schniter, *Onsager-Corrected Deep Learning for Sparse Linear Inverse Problems*, arXiv:1607.05966
- Gladstone et al., *Energy-Based Transformers are Scalable Learners and Thinkers*, arXiv:2507.02092
- *Retrofitting Recurrent Depth into a Pretrained Language Model*, arXiv:2608.11233
- Lanza, Pragliola, Sgallari, residual whiteness principle; Morozov's discrepancy principle
- *ARLoop: Fully-Open Pre-trained Looped Transformers with Attention Residuals*, arXiv:2611.05234
- *Loopback Transformer: Towards a Unified View of Residual Looped Transformers*, arXiv:2611.07226
- *LT2: Linear-Time Looped Transformers*, arXiv:2605.20670
- *StateLoop: Persistent State for Looped Transformers*, arXiv:2610.35544
