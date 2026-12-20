# Hinge fast weights: only the positions the model got wrong write to memory

> Status: **built; `hinge_witnessed` ran** (2026-12-17, omega, 6,144 steps): the
> module is worth 0.013 bits per byte and its grade is at chance, so the hinge
> selects nothing (Section 5a). Built 2026-12-16: `--fast-weights hinge`,
> `hinge_tempered`, `hinge_witnessed` and `hinge_hashed`
> (praxis/fast_weights/); `--omega` ran beta plus
> `fast_weights: hinge_witnessed` (Sections 2a and 2b) with no ablations first,
> and now carries its successor `hinge_enclave`, whose grader the loss cannot reach
> ([chirp_windows.md](chirp_windows.md)). Opened from a proposal to use hinge loss as a
> shared, KL-like signal between layers instead of as a metric: a fast-weight
> control tuned during the forward pass by the distribution of marginal
> improvement, which the training never sees as a loss, with the marginal
> reward discovered through the DEQ's loops (beta solves to a fixed point), and
> with layers sharing their losses unevenly through random or hashed
> distributions, so that the model is forced to discover structure in the
> sharing. The proposal came the same day as the Acceptance paper's
> introduction, which opens on hinge loss: a classifier trained on it is fixed
> by the examples inside the margin, and every other example can be deleted
> without moving the boundary.
>
> Short answer: the version that can work points the hinge at inputs the model
> has already seen. Each position predicts the next position's input, which is
> graded the moment it arrives, and only the positions inside the margin write
> a correction to a fast memory that later positions read. That is test-time
> training with a hinge in place of a smooth loss: confident positions write
> exactly zero. Two parts of the proposal do not survive as stated (Section 2).
> The bar to beat is the self_edit result: fitting the prefix was redundant
> with attention.
> Siblings: [developmental_weights.md](developmental_weights.md) (fast weights
> grown across the solve, chosen by a Siamese prefix judge: this note's judge is
> the real next input), [self_edit.md](self_edit.md) (the redundancy result),
> [switching_equilibria.md](switching_equilibria.md) (the DEQ loop),
> [memory_bases.md](memory_bases.md).

---

## 1. Where this lands

| Question | Short answer |
|---|---|
| Can a hinge drive fast weights with no training loss? | Yes, if it grades something with a true answer. The next position's decoder input is known one position later, so grading it is causal at inference too. |
| Is test-time learning in the forward pass new? | No. TTT layers (Sun et al., 2024) and Titans (Behrouz et al., 2025; Praxis has it as `praxis.memory`) update a memory by an inner loss on the prefix. |
| What does the hinge add? | Exact zero for confident positions. Titans' surprise rule scales every update smoothly; here a position past the margin writes nothing, so the memory holds only the support vectors of the prefix. |
| Is random, uneven loss-sharing crazy? | No. Feedback alignment (Lillicrap et al., 2016) and direct feedback alignment (Nøkland, 2016) carry errors through fixed random matrices, and the layers learn to align with them. |
| Does it keep the model off the cross-entropy minimum? | No. The outer optimizer minimizes cross-entropy of the whole system, fast weights included. What changes is the function: a model that learns from its own misses in context. |

## 2. The idea, stated exactly

At every loop of the solve, with block input `h` and decoder input `x` (the
targets, detached):

    p_s = normalize(P h_s)
    m_s = tau * (cos(p_s, x_{s+1}) - max_{j <= s} cos(p_s, x_j))
    l_s = max(0, 1 - m_s)                       the hinge, multi-class
    e_s = normalize(x_{s+1}) - p_s              the correction
    r_t = sum_{s < t} l_s (q_t . k_s) e_s / (1 + sum_{s < t} l_s)
    h_t <- h_t + O r_t

The candidates are the true next input and every input already seen: a
position is right when it predicts what comes next better than it could by
recalling the past. `O` starts at zero, so step 0 is the model without the
memory. `tau` starts at `sqrt(hidden_size)` (the scale attention puts on a dot
product) and is learned. The read depends on the current state alone, so the
loop map stays one function and the solve keeps a true fixed point, at which
the support vectors and the state agree.

**The training never sees the hinge.** Cross-entropy reaches `P`, `tau`, the
keys and the queries only through what the writes do to the answer: the inner
objective is shaped by the outer one, as in TTT.

**`hinge_hashed`.** Each write lands in one head, the one whose fixed random
direction its target lies closest to (locality-sensitive hashing). Similar
targets share a head and the heads carry uneven loads. Nothing learns the
hash. This is the proposal's uneven, unfair sharing, made concrete for a
decoder with one block: with `num_layers: 1` the "layers" of the proposal are
loops of one function, so the split is across heads.

Two parts of the proposal were changed:

1. **Rewarding improvement across loops with no label invites collapse.** The
   fastest way to improve per loop, or to converge in fewer loops, is to
   contract to a fixed point that carries nothing. developmental_weights.md
   rejected convergence judges for the same reason. Here the margin gain per
   loop is measured on a real target and reported (Hinge Across the Solve),
   and it is not optimized.
2. **A fixed margin on a drifting score fails.** The Titans write gate tried
   three level-based bars and all failed, because the score's level moved
   between passes about as much as its spread; only a causal rank survived.
   The hinge here is a difference between the true candidate and the best wrong
   one, so it has no drifting level of its own, and its width is learned
   through `tau`. If the support share pins at 1 or 0, a causal rank (write the
   bottom k% of the prefix by margin) is the fallback.

## 2a. The continuous hinge: one temperature per head (`hinge_tempered`)

Opened the same day from the question of whether the hinge could be made fully
continuous by a learned blend of two losses, the hinge and a next-latent
objective (NextLat, arXiv:2511.05963, predicts the next hidden state; its
exact loss was not checked), so that every layer's loss becomes a decision.

No blend is needed: the hinge and cross-entropy over the same candidates are
one family joined by temperature. With scores `s_j = cos(p_s, x_j)`,

    CE = log sum_j exp(tau s_j) - tau s_true  ->  tau (max_j s_j - s_true)   as tau grows

which is the multi-class hinge at margin zero. The write weight is the loss's
slope with respect to the true candidate's logit, `w = 1 - p_true`: 0 or 1 at
high `tau` (only the misses write), nearly uniform at low `tau` (everyone
writes). One learned `tau` per head makes the selectivity of each head's memory
something the model decides; the decision is how many examples get to move the
boundary. A blend weight trained on the blended loss drifts to the easier loss;
here `tau` learns only through the read, from the outer cross-entropy.

The Siamese judge proposed alongside it (classify which side of a sign-flipped
periodic support vector is the hinge and which is NextLat, rewarded when right)
was set aside: telling the two losses apart is a question about their shapes
(the hinge has a flat zero region and a kink), not about the data, so its
reward saturates and teaches nothing about the text; a sign flip on a periodic
function is a half-period phase shift, also data-independent. The version that
carries information compares (prediction, true next latent) against
(prediction, decoy), and scoring that comparison is the cross-entropy branch
above (InfoNCE; ELECTRA's discriminator for the same reason). "Don't punish
when right" is the hinge at margin zero; "reward in proportion to confidence"
is cross-entropy; RL on a reward that can be differentiated is a noisier
estimate of the same gradient.

Readings, all under "Fast Weights" in the web app:

| Chart | Keys | What it says |
|---|---|---|
| Temperature by Head | `temperature_h{h}` | The decision itself. All 16 at start. |
| Effective Writers by Head | `writers_h{h}` | `(sum w)^2 / (n sum w^2)` at exit: 1 = everyone writes equally, near 0 = a few support vectors. |
| Write Weight by Head | `write_h{h}` | Mean write weight per head at exit. |
| Effective Writers by Loop | `writers_l{k}` | The same at each loop of the last trained solve: the decision by depth. |
| Write Weight by Position | `write_q{1..4}` | Head to tip of the sequence. |
| Write Weight Across the Solve | `write_first`, `write_exit` | Exit lower = the loops improve what they grade. |
| Effective Writers | `writers_first`, `writers_exit` | Mean over heads. |
| Cost of Pooling the Temperatures (val) | `val_fast_weights_pooled` | Bits lost with every head at the mean temperature: whether the heads' different choices are used. |

The pooling cost is the control for the temperature chart. The temperatures are
a `[8]` parameter, which beta's Muon sends to its Lion secondary (undecayed, as
1-D parameters are there); Lion's sign step moves a parameter at the learning
rate however weak its gradient, so temperatures that part while the pooling
cost stays near 0 drifted.

Step 0 on omega's config (CPU, 2 x 1024 bytes): every head identical (write
weight 0.94 = one minus chance, effective writers 0.99), temperature gradient
exactly 0 until the read's output projection leaves zero. Cost: 2.04 s per step
against beta's 1.44 s on CPU (+42%).

## 2b. The witness (`hinge_witnessed`)

Opened the same day, as a correction to 2a's dismissal of a Siamese module. The
objection there holds only for a judge whose task (which loss is which) is
independent of the data. The proposal restated: a witness made of weights
learned in the forward pass and cut off from the rest of the model, a
partitioned computation that encodes the model's own metrics as constellations
(sampled from noise, refined to a stable geometry) and hands the forward pass
only the encoded, continuous K-sized values, never the raw kink.

What it maps to:

- A witness the optimizer cannot reach is the stop-gradient branch of a Siamese
  pair. SimSiam (Chen and He, 2021) found the stop-gradient is what prevents
  collapse; BYOL's target network and DQN's target network are the same idea.
- Constellations drawn from noise and refined are a moving-average codebook
  (VQ-VAE), k-means run online in the forward pass.
- A scalar handed over as K continuous values is the reason Fourier features
  (Tancik et al., 2020) exist.
- A record the optimizer cannot touch stays an honest measurement: a model that
  could train its witness would learn to make it say whatever lowers the loss.

As built (praxis/fast_weights/hinge_weights/witness.py): testimony = a position's 8 per-head
write weights and its cosine gap; 16 points from fixed noise; running-average
updates (decay 0.99) once per trained forward, from the exit loop, so the solve
stays one function; points winning under a tenth of an even share restart on
random testimony; the soft code is a softmax of negative squared distances over
the witness's own spread (the running mean nearest distance, first set from
the first update). Each position reads the code of the position just before it
and the running mean of its document's codes through one zero-initialized map.
The Siamese comparison proper, the same constellation encoding consecutive
loops, is read out as decision change by loop and not fed back.

Two parts of the restatement do not hold: an encoding the model can decode is
not encrypted, and the record carries no information the grades lacked. What
it adds is computation, a ready summary of how the document has gone.

Readings: Witness Swap Cost (val, each row reads another row's record),
Constellation in Use (perplexity of win counts over points), Movement, Spread,
Restarted Points, Decision Change by Loop and Across the Solve, Size of the
Read.

Step 0 on omega's config (CPU, 2 x 1024 bytes, three steps): 14 of 16 noise
points restarted on the first update; movement 1.24, then 0.017, then 0.004;
usage 0.44, 0.66, 0.77; spread 0.032; decision change falling loop by loop
(0.016, 0.011, 0.007, ...). Codes near uniform (peak 0.08 to 0.14 against
1/16): at init every head decides the same, so there is nothing to tell apart.
About 2.5 s per step against beta's 1.44 s on CPU.

## 3. Prior art, closest first

- **TTT layers** (Sun et al., arXiv:2407.04620): a hidden state that is itself a
  model, updated by a self-supervised loss on each token. Smooth loss, every
  token updates.
- **Titans** (Behrouz et al., arXiv:2501.00663): a memory updated by the
  gradient of an associative loss, scaled by surprise. In Praxis as
  `praxis.memory`.
- **Linear transformers are fast weight programmers** (Schlag et al., 2021): the
  read `sum_s (q_t . k_s) v_s` is a fast weight matrix written by outer
  products. This module is one, with writes weighted by the hinge.
- **Crammer and Singer (2001)**: the multi-class hinge on the margin between
  the true class and the best wrong one.
- **Feedback alignment** (Lillicrap et al., 2016) and **direct feedback
  alignment** (Nøkland, 2016): errors sent through fixed random matrices work
  because the forward weights align with them.

Not searched beyond memory; search before writing any of this up.

## 4. What is already here

- The DEQ loop with a Jacobian-free gradient (`--halting-type equilibrium`):
  every loop records a graph, only the last one's survives, and the module
  runs inside each loop.
- self_edit's result that prefix-fitting was redundant with attention.
- developmental_weights.md's judge: a Siamese prediction of the next position's
  trunk input. The same target is graded here, by a hinge.

## 5. The test (omega)

`--omega` = beta + `fast_weights: hinge_tempered`, +262k parameters (Section 2a
lists its readings). The table below is for `hinge_hashed`, the sparse version
with the uneven split, to run after it:

| Reading | What it says |
|---|---|
| Fast Weights Swap Cost (val) | Bits lost with the read off. The answer; near 0 = self_edit's result again. |
| Cost of Removing the Hash (val) | Bits lost when every head stores every write. Positive = the uneven split is used. |
| Next-Input Hits | Hit rate against chance. At chance while the read is used = the hinge is a learned gate that tracks no prediction. |
| Support Vectors | Share of positions that write. 0.99 at step 0 (checked on CPU): at init the hinge selects almost nothing. |
| Hinge Across the Solve | First loop vs exit. Exit lower = the loops improve what they grade. |
| Contraction, Loops per Solve | The read is part of the loop map; a growing read can weaken the contraction. |

Step 0 on omega's config (CPU, 2 x 512 bytes): 19 loops, converged; support
share 0.993, hit rate 0.045 against chance 0.055, busiest head 2.8x an even
share.

## 5a. Reading omega (`hinge_witnessed`, run `8c37b9485`, 2026-12-17)

At step 6,144, on 64 FineWeb windows the run was not validated on:

- **Swap cost 0.013 ± 0.001 bits per byte** (validation: 0.002 at step 1,024,
  0.012 at 5,120). The read is used.
- **The grade is not.** Setting every write weight to 1 costs 0.0003 ± 0.0002.
  The true next input ranks at the 51st percentile of the inputs already seen;
  effective writers 0.985. Nothing in the path from cross-entropy to the
  predictor rewards predicting.
- **The temperatures drifted** (11.5 to 36.7) with a pooling cost of zero.
- **The witness's record is close to unused** (0.0007 ± 0.0003 when swapped
  between rows): it recorded a grade that said nothing.

The fix, the measurements behind it and the next build are in
[chirp_windows.md](chirp_windows.md): a grader the main loss cannot reach.

## 6. Open questions

- Does `tau` move? Its gradient at init was ~1e-8. Under Muon a `[1]`
  parameter goes to the secondary optimizer, whose sign step moves it at the
  learning rate regardless; if the support share stays near 1 anyway, the
  hinge is doing the job of a constant.
- The proposal's MB = MC halting: stop the solve when the next loop's margin
  gain falls below its cost. Not built; the hinge readings are the first data
  for it.
- A causal-rank margin (Section 2, item 2), if the learned width fails.
- Sharing across depth for a decoder with several blocks, where the proposal's
  "layers" are real layers.
