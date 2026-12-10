# Switching equilibria: solve to a fixed point, jump networks when it won't settle

> Status: **test 1 ran on byte-latent-m to step 17,708, stopped 2026-12-09 (last validation 2.14 bits per byte at 17,412; reading in 8.1); byte-latent-n runs as `beta` on the public CPU server (Section 9)** (2026-12-10);
> scaffolded 2026-12-07: `--halting-type
> equilibrium` (`praxis/halting/equilibrium.py`), run by
> `experiments/byte-latent-m.yml`; Section 8 records what was built and the smoke,
> 8.1 the position, token-to-token and warm-start readings. Opened from a conversation about
> deep equilibrium models ("the answer is the fixed point, not wherever the solver
> started"), the Infinite State Machine of *Splinter Cell: Chaos Theory*, and
> whether a state could jump into a parallel network with a different learned
> function. Prior art searched the same day (Section 3).

---

## 1. The idea

A deep equilibrium model (DEQ) applies one layer `f` until the state stops moving:
`z* = f(z*, x)`. If `f` is a contraction, every starting state reaches the same
`z*`, so the states along the way are irrelevant. The answer depends on `x` alone,
and the gradient is taken at `z*` by implicit differentiation, so the path is never
stored.

The extension: keep K learned functions `f_1 .. f_K`. Solve in one. When a trigger
fires, the state jumps into another function and solves again there. The one
network becomes a swarm of possible networks, with a selection rule choosing which
function a state lives in.

**Triggers, not one trigger.** Failure to converge is the one a DEQ gets for free:
it already measures its residual `‖f(z) - z‖`, and if that stops shrinking the
current function has no fixed point for this input. But a jump can also come
early, before failure is known, on signals available a step or two in:

- surprise: the size of the first refinement relative to the state's running scale
  (what `kl_log_reinject` already reads for its threshold);
- entropy: of the router's own weights, or of an output distribution where the
  model has one (a byte-latent trunk doesn't);
- the residual's slope: shrinking slowly long before it stalls.

A hard threshold on any of these is a discrete event. A smooth one (a jump size that
grows with the signal) stays differentiable, which Section 6 builds on.

The game's "Infinite State Machine" is fiction, and nothing here is quantum. A
classical discrete jump between continuous solvers is a known class of system
(Section 2).

---

## 2. What it is, plainly

- **A switching (hybrid) dynamical system.** Continuous flow inside a mode,
  discrete jumps between modes. The recurrent switching linear dynamical system
  (rSLDS) is the closest learned version: the switch depends on the continuous
  state.
- **Still one function.** Any rule that picks `f_k` from the state makes one
  piecewise function `F(z) = f_{r(z)}(z)`. The jump doesn't escape "one fixed point
  per function"; it builds a function whose pieces are learned networks, with seams.
- **The jump isn't differentiable.** Inside `f_j` the implicit gradient at its fixed
  point is fine. The choice of `j` is discrete: a soft mixture, Gumbel sampling, a
  straight-through router, or reward-style training.
- **Each jump costs a full solve**, on top of DEQs already paying for an iterative
  forward.
- **The convergence residual is a self-judge.** It's computed by the model, so by
  [error_maximization.md](error_maximization.md) Section 2 it adds no outside bits.
  What it buys is compute: checking "did this settle" is far cheaper than checking
  "is this right". Equilibrium Reasoners found the two correlate on puzzles
  (Section 3). Whether they correlate on text is open.

---

## 3. Prior art (searched 2026-12-07)

**The premise that DEQs are under-explored in language modeling was true for
2021-2025 and is no longer.** 2026 brought a burst of fixed-point looped models.

DEQ line:

- Bai, Kolter, Koltun, *Deep Equilibrium Models* (NeurIPS 2019,
  [1909.01377](https://arxiv.org/abs/1909.01377)). The original was a language
  model: a weight-tied Transformer solved to its fixed point on WikiText-103,
  matching comparable models with far less training memory. Follow-ups: Jacobian
  regularization for stability (2021), Jacobian-free backprop (Fung et al.,
  [2103.12803](https://arxiv.org/abs/2103.12803)), TorchDEQ
  ([2310.18605](https://arxiv.org/abs/2310.18605)).
- *Solve the Loop: Attractor Models for Language and Reasoning* (Fein-Ashley,
  Rashidinejad, [2605.12466](https://arxiv.org/abs/2605.12466), ICML 2026). A
  backbone proposes an output embedding and an attractor module solves it to a
  fixed point; implicit gradients, iterations chosen by convergence. Reports a 770M
  model beating a 1.3B Transformer trained on twice the tokens, and "equilibrium
  internalization": training pulls the initial guess near the fixed point, so the
  solver can be dropped at inference. Preprint, self-reported.
- *Fixed-Point Reasoners* (Movahedi et al.,
  [2606.18206](https://arxiv.org/abs/2606.18206)). Convergence itself is the halting
  signal; adds a change to limit oscillation around the fixed point. A later paper
  ([2609.33540](https://arxiv.org/pdf/2609.33540)) finds its residual still near
  1e-2 at halt, so "converged" is approximate.
- *Equilibrium Reasoners* (Huang, Geng, Kolter,
  [2605.21488](https://arxiv.org/abs/2605.21488), ICML 2026). Reasoning as learned
  attractors whose stable fixed points are solutions. Scales **depth** (more
  iterations) and **breadth** (many random initial states, aggregated). Selecting
  by convergence works because residual correlates with correctness. Sudoku-Extreme
  86.4% -> 93.0% (depth) -> 99.8% (depth plus 128 restarts).
- *Towards Looped Models Done Right, Part II: Rethinking at Fixed Points*
  ([2610.06833](https://arxiv.org/pdf/2610.06833)). The closer states get to a fixed
  point, the less the path matters; trains the depth prior and input injection that
  shape those fixed points. Part I ([2610.23036](https://alphaxiv.org/abs/2610.23036))
  covers topology and input injection.
- Convergence in looped LMs is uneven. A mechanistic analysis
  ([2604.11791](https://arxiv.org/pdf/2604.11791)) finds per-layer fixed points and
  stable cycles; a Huginn study (2610.06833) finds tokens settle at different depths;
  [2610.18174](https://arxiv.org/pdf/2610.18174) finds oscillation that does useful
  work, and suppressing it hurts. FlyingStart
  ([2611.34492](https://arxiv.org/pdf/2611.34492)) learns warm starts for fixed-point
  decoding.

Routing among functions in a loop:

- Huginn (Geiping et al., [2502.05171](https://arxiv.org/abs/2502.05171)): a
  recurrent block from a noise start, random iteration counts in training; reports
  "orbiting" on numerical prompts.
- **MoDr** (Zhang et al., ICLR 2026,
  [OpenReview](https://openreview.net/pdf/f0aef629540c0267e524cd7bf8506007d7a5920e.pdf)).
  The closest to this note: Huginn's block copied into N branches (frozen shared
  block plus a LoRA each), a hard-gated router picks a branch from the hidden state
  at every step. Routed 69.22 average vs 66.41 for random routing. It switches at
  every step by router, not on failure, and does not solve to a fixed point.
- MoEUT (Csordás et al., NeurIPS 2024, [2405.16039](https://arxiv.org/abs/2405.16039)):
  a shared-layer Transformer with fine-grained experts, routed every pass.
- Mixture-of-Recursions (Bae et al., NeurIPS 2025,
  [2507.10524](https://arxiv.org/abs/2507.10524)): routers pick how many recursions
  each token gets.

Switching dynamics outside language:

- rSLDS (Linderman et al., AISTATS 2017,
  [1610.08466](https://arxiv.org/abs/1610.08466)): switches between linear dynamics
  depend on the continuous state. Switching RNNs (Zhang, Saxena, NeurIPS 2024).

**Not found:** switching to a different learned function *because* the current one
failed to converge. MoDr switches every step by router; Equilibrium Reasoners
restarts the *same* function from new noise and selects by residual. The jump on
non-convergence sits between them. That's a gap in what the searches surfaced, not
proof nobody has done it.

---

## 4. What Praxis already has

- **`kl_log_reinject` halting** (`praxis/halting/reinject.py`): Huginn's forward.
  The loop state starts from noise, re-reads the input at every step (DEQ's input
  injection), and each position exits once successive steps stop moving it. That's
  most of a DEQ forward already; what it lacks is the implicit gradient at the
  settled state and a residual readout.
- **Controllers** (`praxis/controllers/`): `SequentialDecoder` lets a controller
  pick the next expert from the hidden state at each step (Pathfinder gates on the
  current state). That's MoDr's shape, the routing half of a jump.
- **Ouroboros** (`praxis/activations/ouroboros.py`, [ouroboros.md](ouroboros.md)):
  the Jacobian-free gradient (no backprop through the solve, one differentiable step
  at the settled state), and a warning. Iterating Serpent to convergence *without
  input injection* turned it into a quantizer: 4096 inputs landed on 8 lattice
  sites. A fixed point that doesn't depend on `x` collapses. Every function in the
  swarm needs `x` re-injected, as `kl_log_reinject` does.

---

## 5. Tests, cheapest first

0. **Is there anything to trigger on?** On a `kl_log_reinject` run, log per position
   whether the state settled within budget, and the per-token loss of positions that
   did and didn't. If nearly every position settles, the jump has no work to do;
   stop there. If unsettled positions carry higher loss, failure marks hard tokens,
   which is what the trigger needs.
1. **A DEQ mode for the loop, just to say we can.** Solve each position to a
   residual tolerance (with a step cap), take the gradient at the settled state
   (Jacobian-free first, implicit later), log residual, solver steps and memory.
   Read it against the run's own budgeted trend.
2. **K functions, jump on stall.** Start as MoDr does: one shared block plus K small
   per-function deltas. A position whose residual stalls jumps to another function
   and solves again. The control lives in the same run: at each stalled position,
   a coin decides between the router's pick and a random function, so both arms
   see the same hard positions; read post-jump residual and loss per arm.
3. **Jump vs restart.** At the same compute, compare jumping to another function
   against Equilibrium Reasoners' restart of the same function from new noise, again
   per stalled position within one run.

4. **Persistent jumps.** A jump carries forward in the sequence: later positions
   start in the function (or router state) the last jump landed in, instead of the
   original. Section 6.1 has the design. In-run control: a coin per sequence picks
   persistent or reset-per-position, and the reading is loss on the positions after
   a jump in each arm.

Kill condition for the whole thread: test 0 finds almost nothing unsettled, or test 2
finds the router's jump no better than a random one.

---

## 6. Variant: a carried SMEAR router (the soft jump)

Instead of jumping between K separate functions, the state carries a small router
`r` with it. Each step merges a bank of expert parameters by `softmax(r)` (SMEAR),
applies the merged function, and updates the router from the new state:

    w   = softmax(r)
    z'  = f_w(z, x)            # f_w = base + sum_k w_k delta_k
    r'  = r + eta(s) * (g(z', x) - r)

`eta(s)` is the jump size, grown by surprise or entropy `s`: a smooth version of the
early switch in Section 1.

**It is still a fixed point, of the joint state `(z, r)`.** Differentiability isn't
what makes it one; a fixed point is wherever the joint map stops moving.
Differentiability is what lets the implicit gradient be taken there, and what lets
the router learn. It removes Section 2's discrete-choice problem.

What follows from that:

- **At the fixed point the router has stopped too**, so each position ends in one
  merged function `f_{w*}`. The swarm lives in the path; the answer is one network
  per position, and which network is part of the equilibrium, chosen by `x`.
- **Chattering.** A sharp router flips between experts, the joint map stops being a
  contraction, and the state oscillates between modes. Switching systems know this
  failure by that name. Damping (`eta < 1`) and router temperature are the knobs;
  the router's share of the joint residual says when it is the router that won't
  settle.
- **A constant router is also a fixed point.** `praxis/routers/smear.py` already
  notes it: under one shared merge every example gets the same routing gradient.
  Routing per position (the `token` reduction) is what lets positions differ.

Praxis fit: `praxis/routers/smear.py` is base plus low-rank deviations on a single
shared block reused at every layer position (`LAYER_LAYOUT = "shared"`), and the
`token` reduction is affordable on Linear targets because the merged weight is never
materialized. With `kl_log_reinject`'s loop that is most of the forward. New: the
router state carried across steps, the jump size `eta(s)`, and the joint residual.

### 6.1 Persistent jumps

Proposed 2026-12-07: once a position jumps, later positions should keep going into
the new function rather than start from the original each time. The mode becomes
state carried along the sequence, not only along depth: position `t`'s router
starts from position `t-1`'s settled router `r*_{t-1}` (causal, only the past).

- **Precedent.** Switching models over time do exactly this: an HMM's mode persists
  between steps, and the sticky HDP-HMM (Fox et al., 2008) adds a self-transition
  bias so modes don't flicker. rSLDS (Section 3) carries the mode the same way.
  Warm-starting a solve from the previous token's fixed point is already DEQ
  practice (TorchDEQ; FlyingStart learns it).
- **Training stays parallel.** A carried mode looks like an RNN over tokens, which
  would serialize training. It doesn't have to: if every position iterates
  together, as in the original DEQ (which solves the whole sequence's fixed point
  at once under causal attention), then `r_t <- g(z_t, r_{t-1})` is just one more
  term in the joint update, and the carried mode is part of the sequence's fixed
  point. Solving a sequential recurrence as a parallel fixed point has precedent
  (DEER, Lim et al., ICLR 2024; from memory, not searched).
- **What Praxis has.** SMEAR's default `example` reduction routes every position on
  the running mean of its prefix: routing already persists, softly and without
  jumps. That's the existing baseline a carried mode has to beat.
- **It needs an exit.** A persistent mode with no way back locks the rest of the
  document into one jump. Decay toward the base router, the same triggers jumping
  back, and a reset at document boundaries.
- **Two outcomes worth separating.** A jump that persists can track a real regime
  change (prose to code, a new speaker), or compound an early mistake across the
  rest of the sequence. Loss after jumps, split by how far after, tells them apart.
- **Generation.** The carried mode is one more piece of recurrent state to cache,
  beside K/V.

### 6.2 No way back: the model as the state

The user's push back on 6.1's "it needs an exit": a model is an arrangement of
weights, which is a state, so a system could discard the previous model and keep
generating new ones, as hypernetworks do.

- **"States irrelevant" means forgetting.** A contraction makes the start
  irrelevant because it forgets it. Applied to weights: if the generator
  `theta_t = G(theta_{t-1}, x_t)` forgets old models, no route back is needed,
  because returning is just being driven there again by the input. If it doesn't
  forget, an early jump holds forever, and 6.1's exit is the patch. Which one a
  build has is the decay of `G`.
- **It exists, and Praxis runs it.** Fast weights (Schmidhuber, 1992); linear
  attention as a fast-weight programmer (Schlag, Irie, Schmidhuber, 2021); test-time
  training layers whose hidden state is a model (Sun et al., 2024); HyperNetworks'
  per-step weights (Ha et al., 2016); a self-referential weight matrix that rewrites
  itself, rewriter included (Irie et al., 2022). In Praxis: Gated DeltaNet's state is
  a linear model rewritten every token by the delta rule, its gate discarding the
  old one; Titans memory is an MLP trained per token. From memory, not searched.
- **SMEAR is already a small hypernetwork.** The router outputs K coefficients over a
  fixed basis of expert deviations. "Spawning new models" widens that basis: at the
  limit, the per-token write is a free-form update, which is what Gated DeltaNet's
  outer-product write is.
- **What "forever new" can and can't mean.** With the generator's own weights fixed,
  every model it spawns comes from one family defined by `G`: infinitely many
  states from a finite machine, which is also what any continuous-state RNN is. New
  information in a spawned model can only come from the input; what the loop adds
  is computation, recombining it. For the family itself to change, `G` has to
  change: training, or a self-referential rewrite.
- **Where it meets the fixed point.** Per position, solve `z` to its fixed point
  under the current model, then write the next model. That is a DEQ inside a
  fast-weight recurrence, and the carried router of Section 6 is its smallest case.

If "bank of expert states" means stored state vectors rather than expert weights,
that's a different, older fixed point: the modern Hopfield update
`z' = X softmax(beta X^T z)` iterates over a bank of stored states.

---

## 7. Open questions

- Does each piece keep a fixed point? A jump into a function that is itself not a
  contraction for that state just moves the orbit.
- Hard jump or soft mixture (Section 6)? Soft is differentiable, but at the fixed
  point it settles on one merged function per position; whether the merged
  functions stay distinct or drift to one average is a reading, not a given.
- Training signal for the K functions: they only see positions that stalled
  elsewhere, so a rarely firing trigger leaves them untrained. Needs the usual MoE
  balance (MoDr uses a gate bias, not an auxiliary loss).
- Oscillation as computation: 2610.18174 says some orbiting does work. A trigger on
  stalled residual would jump away from it. Read whether jumped positions lose that.

---

## 8. What was built (2026-12-07)

`--halting-type equilibrium`: `kl_log_reinject`'s noise start and input re-read,
iterated in training and inference until the whole state's relative residual is
under 0.01 or `depth // num_layers` loops run out, with the Jacobian-free gradient
(state detached at every loop start, backward through the last loop). Blocks see
the first loop's depth indices on every loop (`block_depth`, `folds_depth`), so
per-depth activation banks, depth scaling and widths can't make each loop a
different function. Readings per mode: loops, converged share, residual at first
refinement and exit, contraction per loop, and the share of positions under
1e-1/1e-2/1e-3 at exit (test 0). Four Research cards plus the Halting
Distribution.

`experiments/byte-latent-m.yml`: byte-latent-g with one trunk block as `f`,
32-loop budget.

Smokes (hidden 256, 4 x 2048 bytes of next/*.md, 60 steps, this GPU):

| f | loops | contraction | converged | loss @59 | ms/step | peak MB |
|---|---|---|---|---|---|---|
| -g's 4 blocks | ~2.8 | 0.06 (eval 0.017) | ~1.0 | 2.66 | 479-633 | 1064-1081 |
| 1 block | ~25 of 32 | 0.84 | 0.53 | 2.66 | 596-609 | 916 |
| 1 plain block, one pass | 1 | - | - | 2.78 | 226 | 767 |
| -g's 4 plain blocks, one pass | 1 | - | - | 3.14 @29 | 391 | 971 |

With four blocks as `f`, the loop learned to ignore its own state within 50
steps: the four blocks are already a complete trunk, so the DEQ was one in name
only. One block (Bai's design) contracts slowly, uses most of the budget, and
leaves ~8% of positions above 1e-2 in training: material for test 0. Watch for
contraction climbing toward 1 with converged falling, the known DEQ instability;
Jacobian regularization (arXiv:2106.14342) is the published fix, not built.

Not built: the exact implicit gradient, the per-position loss split of test 0,
and tests 2-4.

### 8.1 Padding, position, time and warm-start readings (2026-12-07)

Prompted by the paper's hum-and-chirp claim (research/, "information density";
[information_density.md](information_density.md)), which the solve makes
measurable.

- **Padding fix.** Byte-latent patch sequences are padded at the tail, and the
  stop rule counted padded positions. It now reads the decoder's `valid` mask
  (new `BaseHalting.mask` hook). Loops fell from ~14 to ~7 at the same loss: the
  padding had been holding the solve open, and the fixed point did not move.
- **Settling by position** (`residual_{head,q2,q3,tip}`, quarters of each
  sequence's real positions). Caveat on the card: a causal solve settles
  head-first by construction, so that shape is not evidence for the chirp.
- **Token-to-token change** (`time_residual`, per quarter too) against the
  loop's input (`input_time_residual`) and random pairs from the same sequence
  (`pair_residual`, the control).
- **Warm-start probe** (training, every 16th forward, no gradient, via a new
  `wants_probe`/`probe` hook and `SequentialDecoder._loop_once`). Re-solve from
  the previous token's fixed point (warm) and from a random token's (random).
  Loops per position are compared only over positions that settled in all three
  solves. `start_gap` = distance between the warm and cold end states: the
  start-independence reading that was on the not-built list.

Smoke at 240 steps (same setup as above):

| reading | value |
|---|---|
| neighbor distance / random pairs / input neighbors | 0.16-0.20 / 0.17-0.20 / 0.74 |
| loops per position: warm / random / cold | 3.3 / 3.3 / 5.4 |
| whole solve: warm / cold | 3.6 / 6.7 |
| start gap | 0.003-0.014 |
| exit residual head / middle / tip (eval) | 0.006 / 0.001 / 0.015 |

The fixed point is unique: the start gap sits at the 0.01 tolerance. The solve
makes tokens about 4x more alike than its input. But a random token of the
same sequence is as close as the neighbor, and as good a warm start. So the
likeness is one shared component every token carries (a hum), not order. The
chirp-along-time prediction is "neighbor under pair, warm under random"; at 240
steps it is absent. Read on -m itself. A smoke this short is not the verdict.

**Reading on byte-latent-m at step 15,363** (2026-12-09, run `c0259d078`, about
30 hours). The solver is healthy: about 7.5 loops of 32, contraction 0.48 (the
DEQ failure is contraction climbing toward 1; it fell from 0.9), every solve
converged, and the start gap is 0.010, so the fixed point is still unique. Exit
residual is flat by position (0.007 to 0.008 in every quarter). Test 0 has
material: 6% of positions (eval; 11% in training) sit above 1e-2 at exit. The
per-position loss split that decides test 0 is still not built.

The chirp along time has appeared, on both readings:

| reading | 240-step smoke | step 15,363 |
|---|---|---|
| neighbor / random-pair distance (eval) | 0.16-0.20 / 0.17-0.20 | 0.17 / 0.21 |
| neighbor / random-pair distance (train) | | 0.17 / 0.32 |
| loops per position: warm / random / cold | 3.3 / 3.3 / 5.4 | 3.2 / 4.1 / 7.3 |

A neighbor's fixed point is now closer than a random token's and a better warm
start, so the fixed points carry order, not only the shared hum. Learning:
validation 3.39 to 2.17 bits per byte, still falling slowly; trunk swap cost
rose from 0.01 to 0.09 bits, so the decoder reads more of the solved trunk;
context gain fell from 0.15 to 0.12; copy gain is about zero.

---

## 9. The loop reads its own history: byte-latent-n (2026-12-09)

**The idea (the user's).** WhiteMatter mixes K/V sources across layers. In a
solved loop the layers are turns, and only the last turn carries gradient
(Jacobian-free). So keep each turn's input, and let every turn's attention build
its keys and values from a learned mix of its input at that turn and the two
before it. Every depth of the computation then reads a different set of three,
one of them with gradient and two without.

**Why near-copies are not empty.** My first answer was that at the fixed point
the late turns are near-copies of the final one (-m: first residual 0.45,
contraction 0.48, so loops 5 to 7 differ by 1 to 2%), and that the turns that
do differ depend on the start. The user's objection: the paper's own claim is
that small changes carry geometry, and a magnitude reading misses it
(information_geometry.md says the same). It holds, and it has a precise form.
Near `z*`, `z_k - z* ≈ J^k (z_0 - z*)`: each turn applies the Jacobian at the
answer once more, so the late turns run power iteration on it. The direction of
their difference converges to the answer's softest direction, the ratio of
successive differences to its contraction there. Both are properties of the
fixed point, which holds them only implicitly. It also matches
recurrent_depth_concentration.md's prediction that deviation concentrates
across loop steps. What depends on the path is the size and sign of each mode
(the start, and where the solve stopped).

**What was built** (general, so other WhiteMatter-style mixes are profiles):

- `--kv-mixing` (registry namespace `kv_mixing`, praxis/attention/source_mixing.py).
  A per-position router from the concatenated sources to signed, unnormalized
  weights for keys and for values; the mix rescaled to the own input's RMS; the
  identity at init. A source bank holds every mixing layer's sources for one
  solve, cleared by the sequential decoder at every forward and through a new
  `restart` hook before each probe solve that starts over. A profile picks the
  bank entries: `loop_history` (own input, previous 2 loops, stored detached).
  A depth mix across layers would be a new profile only.
- Readings (Source Mixing cards, keys and values as two lines on each): mean
  signed router weight per source (this loop, 1 and 2 loops back), the other
  sources' share of |weight|, the share of positions taking a loop-to-loop
  difference, and the shift of the mixed source from the own input, all read at
  the loop with gradient (probe and validation solves leave them alone); `val_source_swap`,
  the bits lost when every other source is replaced by the own input
  (praxis/metrics/source_probe.py); and, on the equilibrium probe for every run,
  `tight_gap` / `tight_loops` (two cards): the solve continued to a tenth of
  the tolerance.
- `experiments/byte-latent-n.yml`: -m plus `kv_mixing: loop_history`. Paper:
  framing `attention-source-mixing` (after halting-equilibrium) with inline
  `paperSourceMixingReading`.
- **Where it runs (2026-12-10):** as `experiments/beta.yml`, the tracked config
  of the public server (ARM Ampere, 4 cores, 24 GB, no GPU), because this
  machine's GPU stays busy. beta = -n with the local data directories dropped
  (the focused collection only; git_history dropped, the server has no git), discord off, `device: cpu` and Lion instead of
  AdamW (the user's choice: one moment buffer, a sign update). With data and
  optimizer both changed, read beta against itself, not against -m: the swap
  cost, the start gap and the tighter solve are its in-run controls. Measured here on 4 x86 threads:
  4 to 5 s per microbatch at init (solve about 18 loops), so 35 to 40 s per
  optimizer step; expect roughly 1 to 2 minutes on Ampere, around 1,000 steps a
  day. Generation works with the mix (about 0.1 s per byte).
- Checked on CPU: the mix is exactly plain attention at init; each loop reads
  its previous two inputs, detached; the router trains; the probe restarts the
  history; the swap removes what a perturbed router reads. Not run on GPU yet
  (-m holds it).

**Prediction, written before the run.** The router leaves the identity, with a
share of positions taking differences above zero, and the swap cost is
positive: the history is read. The start gap stays near 0.01 and the tighter
solve moves the answer little: what it reads is geometry, not path. Failure
modes, each readable in-run: the router stays at the identity (nothing
learned); the swap cost is positive but the start gap or tight gap rises (it
learned the path); or the contraction climbs toward 1 (the history destabilized
the solve). The private -n's validation bits could be read against -m at equal
steps, since one key differs; beta's cannot (data and optimizer differ too).
