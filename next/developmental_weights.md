# Developmental weights: fast weights grown inside the solve, chosen by a Siamese judge

> Status: **idea, nothing built** (2026-12-10). Proposed run: `byte-latent-p`, one
> change against byte-latent-m (Section 7). Opened from a conversation about fast
> weights that take shapes of their own during the forward pass: what if a layer
> ran on a learned blend of ordinary parameters (the grounded prior) and fast
> weights, with a bank of fast weights blended like a mixture of experts?
> Dawkins' biomorphs came up the same day (the paper's Section 8.6, where Ghost
> Notes was added as cumulative selection in practice): genes that code the
> development, not the form. The question became whether a forward pass could
> carry developmental structure, so that each pass "evolves" toward a solution,
> and where a Siamese network fits (as the judge). The DEQ runs (byte-latent-m,
> -n, -o) supply the loop. Later the same day: a noise pass as the judge's
> floor (4a), noise as the source of variation the judge selects from (4b),
> and constant blend weights as the way around best-of-N (4c). Two days later
> (2026-12-12): every weight mirrored by a fast one, with the fast weights
> written as a harmonic field over weight space (4d).
> Prior art below is from memory and was **not
> searched**; search before building.
>
> Short answer: the blend is old (differentiable plasticity, 2018), and Praxis
> already has fast weights (Gated DeltaNet, Titans memory). What looks new is the
> combination: fast weights that develop across the solver's loops, not
> along the sequence, with a bank of them selected per position by the
> network's own Siamese comparison against the prefix it has already seen.
> Siblings: [switching_equilibria.md](switching_equilibria.md) (K functions and a
> jump rule, the same bank-plus-selection shape), [self_edit.md](self_edit.md)
> (the bound and the redundancy result that frame this),
> [error_maximization.md](error_maximization.md) (variation plus an exact judge,
> outside the model), and
> [memory_bases.md](memory_bases.md) (function classes for fast-weight memories).

---

## 1. Where this lands

| Question | Short answer |
|---|---|
| Is a learned blend of fast and slow weights new? | No. `W + α ⊙ Hebb` with per-connection `α` is differentiable plasticity (Miconi et al., 2018). Fast plus slow weights, summed, goes back to Hinton and Plaut (1987). |
| Is a bank of fast weights new? | Partly. Gated DeltaNet's heads are a bank, but nothing selects among them. A SMEAR-style blend of fast weights, chosen per position, is not something Praxis has. |
| Can a forward pass carry developmental structure? | Yes, if slow weights encode the update rule and fast weights are what that rule grows. That is the biomorph relation (genes code development) and also the meta-learning one (slow weights parametrize plasticity). |
| Does each pass evolve toward an optimal solution? | Toward a **self-consistent** one, not an optimal one. In a DEQ the pair (state, fast weights) settles where the weights are what the state would write and the state is what those weights produce. "Optimal" exists only relative to a judge. |
| Can the network judge itself? | Yes, if the judge is grounded in data the candidates cannot control: how well each candidate predicted the prefix positions already seen, compared in a shared (Siamese) embedding with a stop-gradient on the target. A judge by agreement or by convergence alone is gameable (Section 4). |
| Does it add information? | No. The prefix and the weights already hold it (self_edit.md, Section 3). It adds computation, so the baseline is the same solve with the fast path off, read in-run. |

---

## 2. The idea, stated exactly

**The blend.** A layer runs on `W_eff = W_slow + α ⊙ W_fast`. `W_slow` is trained
across the dataset and fixed at inference: the grounded prior. `W_fast` is
written during the forward pass from the current state. `α` is learned and says
how plastic each connection is; `α = 0` recovers the ordinary layer.

**Development.** The slow weights include the *rule* that writes `W_fast`: which
keys and values it stores, how fast it forgets, how hard it corrects. That rule
is the genotype. The fast weights it grows for one input are the phenotype. In
biomorph terms, the genes never code the form; they code the development that
grows it.

**The axis.** Every published fast-weight system develops along the sequence:
the weights at position t summarize positions before t. A solved loop offers a
second axis. Under `--halting-type equilibrium` the trunk is one block iterated
until the state stops moving, so the fast weights can be rewritten at every loop
from that loop's state. They then develop across depth, which is developmental
time, and converge together with the state.

**What the fixed point does to development.** At a fixed point `z*` the fast
weights are a function of `z*` alone (any carried state solves to
`W* = U(z*) / (1 - λ)`), so the path is erased, exactly as byte-latent-n's
history argument found for the state itself. This matches biomorphs, whose
development is deterministic given the genes. What the loop buys is the
self-consistency in Section 1, not a memory of the route.

**The bank.** Keep K candidate fast weights, each grown by its own rule (its own
key, value, gate and decay projections: K genotypes). A per-position selection
blends them. Because a fast weight is read linearly, `Σ_c w_c (x W_c) = x (Σ_c
w_c W_c)`, so blending the reads is blending the weights: SMEAR over fast
weights, with no merge materialized.

**Selection.** The blend weights come from a judge (Section 4). Soft selection
(a softmax with a learned temperature) keeps the solve's map smooth; a hard pick
would make it discontinuous and is a variant, not the default.

---

## 3. Prior art, closest first (from memory, not searched)

- **Differentiable plasticity** (Miconi, Clune and Stanley, ICML 2018,
  arXiv:1804.02464): `W + α ⊙ Hebb`, `α` learned per connection, trained by
  backpropagation. The blend in this note, exactly. **Backpropamine** (Miconi et
  al., ICLR 2019, arXiv:2002.10585) adds a learned neuromodulatory signal that
  gates when the trace is written: a learned *when*, the nearest thing to a
  judge in that line.
- **Fast weights:** Hinton and Plaut (1987), slow plus fast weights summed;
  Schmidhuber (1992), a network that programs another network's fast weights;
  Ba et al. (2016, arXiv:1610.06258), fast weights attending to the recent past.
- **Linear attention is a fast-weight programmer** (Schlag, Irie and
  Schmidhuber, 2021, arXiv:2102.11174). The delta rule appears there as the
  error-correcting write; Gated DeltaNet (Yang et al., arXiv:2412.06464) is its
  gated form and is in Praxis.
- **Test-time training layers** (Sun et al., 2024, arXiv:2407.04620) and
  **Titans** (Behrouz et al., arXiv:2501.00663): fast weights grown by a gradient
  step on a self-supervised inner loss. The inner loss is their judge, and it is
  grounded in the input, which is the property Section 4 keeps.
- **HyperNetworks** (Ha, Dai and Le, 2016, arXiv:1609.09106): one network emits
  another's weights. **HyperNEAT** (Stanley et al., 2009) and **growing neural
  cellular automata** (Mordvintsev et al., Distill 2020) are developmental
  encodings: compact rules that grow structure, the biomorph idea in neural form.
- **Siamese networks** (Bromley et al., 1993): two inputs through shared
  weights, compared in the embedding. **SimSiam** (Chen and He, 2021,
  arXiv:2011.10566) and **BYOL** (Grill et al., 2020, arXiv:2006.07733) show the
  failure mode, collapse to a constant, and the fix: a stop-gradient on one
  branch.
- **Deep equilibrium models** (Bai, Kolter and Koltun, 2019, arXiv:1909.01377),
  with the Jacobian-free gradient byte-latent-m uses (Fung et al.,
  arXiv:2103.12803).

Not found from memory: fast weights developed along a solver's loop, or a bank
of them chosen by a judge that is the network itself. A search should target
exactly those two.

---

## 4. The judge: where a Siamese network fits

The judge has to answer "which candidate is better here?" at inference, where
there is no loss. Three ways for the network to judge itself:

**(a) Convergence.** Score a candidate by how well the solve settles under it:
the residual `‖f(z) - z‖` the DEQ already measures (switching_equilibria.md's
trigger). Rejected as the judge: it rewards contraction, not correctness. A
candidate that makes f ignore its state settles fastest, which is byte-latent-m's
four-block failure. It stays useful as a read.

**(b) Agreement.** Score candidates by how much they agree with each other.
Rejected: this is consensus, the regime the paper argues against, and it rewards
the bank collapsing to one candidate.

**(c) Prediction of the seen prefix, compared Siamese.** Score each candidate by
how well it predicted positions the model has already been given. A shared
tower `g` (one linear map and a norm: the Siamese weights) embeds both sides:

- prediction: `p_{c,s} = g(z_s + α ⊙ r_{c,s})`, the state at position s with
  candidate c's fast read;
- target: `stopgrad(g(e_{s+1}))`, the trunk input at the next position, which
  the model already holds;
- score at position t: a causal running average over `s < t` of
  `cos(p_{c,s}, target_{s+1})`, cheap as a cumulative sum.

The selection at position t is `softmax_c(score_{c,t} / τ)`. Every term comes
from positions up to t, so it is causal. The target side is data the candidates
cannot change, and the stop-gradient keeps `g` from making the comparison
trivial (SimSiam's fix). This is the network judging itself in the strict sense:
the same weights embed what it predicted and what arrived. It is also Titans'
surprise, made comparative across a bank and read per position.

**No auxiliary loss.** `g` and `τ` learn only through the language-model loss,
via the selection they drive. An auxiliary Siamese loss would bring a weight to
tune per run, which this repo avoids. The cost is that nothing forces `g` to stay
a prediction judge beyond its causal, stop-gradient form; Section 7's reads
check whether it does.

**The degenerate judge is visible.** If `g` goes constant, every candidate
scores the same, the selection goes uniform, and the bank becomes a plain
average. That is harmless and readable: score spread across candidates near
zero, selection entropy at `log K`.

---

## 4a. A second judge: the input pass against a noise pass

Raised the same day, as an alternative to 4(c): run the solve twice with shared
weights, once over the inputs and once over noise, and judge at each depth which
of the two to activate. It is a different mechanism, and arguably the more
Siamese one: the same network on two inputs, compared.

**Which pass is which axis.** By the paper's own definitions (Definitions, "Bias
and variance, in these terms"), bias is the part of the function shared across
all inputs and variance the input-conditional deviation on top. A pass over
noise carries no information about this input, so its state is the model's
input-independent response: the **bias**. The input pass minus the noise pass
is the **variance**. That is the reverse of the first intuition, which paired
inputs with bias and noise with variance. Read with the paper's definitions,
the two passes split the paper's two axes apart:

    z = z_noise + g * (z_input - z_noise)

`g` is a per-position, per-depth gate. `g = 1` is the ordinary model; `g < 1`
leans on the prior where the input adds nothing; `g > 1` amplifies the
deviation where it carries the answer. Moving `g` independently of `z_noise` is
the paper's central claim, that bias and variance are orthogonal coordinates
and not one dial, built as a mechanism.

**This is classifier-free guidance.** Diffusion models run a conditional and an
unconditional pass and output `uncond + w * (cond - uncond)` (Ho and Salimans,
arXiv:2207.12598); the same trick works for language models (Sanchez et al.,
arXiv:2306.17806). Contrastive decoding subtracts a weaker model's view the same
way (Li et al., arXiv:2210.15097). Telling data from noise is also a
long-standing way to learn without a normalizer (noise-contrastive estimation,
Gutmann and Hyvarinen, 2010). What is new here: guidance is a fixed scalar
applied to outputs, and this gate is learned, varies per position, and acts at
every loop of the solve.

**As the judge's null.** The noise pass also fixes 4(c)'s weakness, which is that
a raw prediction score has no zero. Score how much better the input pass
predicts the seen prefix than the noise pass does:

    Δ_t = cos(p_input, target) - cos(p_noise, target)

Positive means the input carries predictive information at that position and
depth; near zero means the prior already has it. That is the noise floor this
repo uses elsewhere (error_maximization.md's random arm), applied per position.
`g` can be driven by `Δ`, or learned directly with `Δ` only read.

**What the noise should be.** Each null defines a different bias, so the choice
matters:

- Gaussian noise in embedding space is off-distribution, so `z_input - z_noise`
  would mix "has information" with "looks like data at all". Avoid.
- Random bytes drawn from the corpus's byte frequencies give the prior with no
  content.
- The input shuffled within each patch, or patches shuffled, keeps the unigram
  statistics and destroys order: the difference then isolates what order
  contributes.

**Costs and failure modes.**

- Twice the compute, unless the noise pass is shared: it is input-independent,
  so one noise sample per batch serves every row (`+1/B`), or an EMA of its
  fixed point serves every step.
- Gaming: if gradients reach the noise branch, the model can make the noise pass
  strange to inflate the difference. Stop-gradient on `z_noise`; the shared
  weights still learn through the input pass.
- Instability: guidance at large `w` degrades samples, and in a DEQ `g > 1`
  can push contraction past 1. Bound `g` (for example to [0, 2]) and watch the
  converged rate.
- Deflation: if `z_noise` is nearly constant, the formula is a per-position
  scale and shift of the state, which a norm layer already does. The mechanism
  is only new where `z_noise` varies with position and depth and `g` varies
  with the input. Read: replace `z_noise` with its running mean on a probe batch.
  No bits lost means it was an affine all along.

**Reads, if built:** `g` by depth and position (where the model leans on the
prior and where on the input); `Δ` by depth (does the input's advantage grow or
shrink as the solve settles: the hum and chirp question, read as information);
the constant-null probe above; and -m's converged rate.

**Relation to the bank.** The two judges answer different questions. 4(c) asks
which of K developmental rules predicted the prefix best. 4a asks how much of
the input's deviation to apply over the prior. They compose: a bank of fast
weights on the input pass, with `Δ` as the calibrated score. As a first build,
4a is the simpler one (no bank, one gate, one extra pass) and the more direct
test of the paper's claim, so it is a candidate for byte-latent-p in place of
Section 7's bank.

---

## 4b. Noise as variation, the judge as selection

Raised the same day, after the noise pass of 4a: training *on* noise teaches
nothing about the data, but a judge might find that some random draw represents
the data better than the prior does, and keep it. Then the model has learned
something from the noise, by judging it better than the prior.

**The distinction that makes this work.** Two different uses of noise:

- **Noise as data.** Random bytes with a next-byte target. The best predictor of
  them is the byte frequencies regardless of context, so the gradient teaches the
  model to ignore context on noise. Nothing about the data is learned, and a DEQ
  trained this way most likely sends noise inputs into one shared basin (an
  input-independent "no information" point, the solve's version of ghostmax's
  ghost).
- **Noise as candidates.** Random perturbations of the computation (fast
  weights, states, or a pass conditioned on a noise sample), each scored by the
  grounded judge of 4(c) and 4a against the prefix the model has already seen.
  The winner is whatever random structure happens to fit the data better than
  the prior.

The second is evolution in the strict sense: variation is random, selection is
not. Information about the data still enters only through the judge, whose
target is the data. The noise contributes **search**, not information. That is
consistent with self_edit.md's bound (a deterministic self-edit cannot add
information) because a noise-driven search is no longer deterministic: it can
find a candidate the gradient never proposes, the way Dawkins' biomorphs reach
forms nobody designed. "It learned something from the noise" then has a precise
meaning: the noise proposed it, the data chose it.

**Why random candidates can beat the prior.** Random structure is a better
representation than it sounds. Random features approximate kernels (Rahimi and
Recht, 2007); reservoir computing trains only a readout over a fixed random
recurrent network; a randomly weighted network contains subnetworks that perform
well without any weight training (Ramanujan et al., arXiv:1911.13299). This
repo's own harmonic basis is random in this sense: the phases are seeded once by
Weyl equidistribution and never trained. The prior is the slow weights' best
average over the dataset; a random draw is not bound to that average, so on some
inputs and positions it can sit closer to the answer.

**Evolution strategies are the training-time version.** ES estimates a gradient
from random weight perturbations scored by a fitness signal (Salimans et al.,
arXiv:1703.03864): learning from noise, judged. What is proposed here is the
same loop inside one forward pass, with the Siamese judge as the fitness signal.
Within a pass, nothing is learned permanently. To keep what the judge finds:

- **within a pass:** the winning candidate is retained and becomes the next
  loop's parent (Section 5's offspring variant, with random mutations in place of
  learned directions: the literal Darwinian form);
- **across training:** the slow weights learn from the selected candidates
  through the ordinary loss, since the loss is computed on the selected
  output. A candidate that wins often pulls the prior toward itself, the way a
  retained mutation becomes part of the genome.

**The danger is the winner's curse.** With N random candidates, the best score
beats the prior by chance alone (the expected maximum of N noisy scores grows
like `σ √(2 ln N)`). A judge that keeps the best of many draws will always find a
"better" one. The causal running score of 4(c) is the built-in defense:
selection at position t uses only positions before t, and is then applied at t,
so every choice is tested on data it was not chosen on. The read that separates
signal from luck:

| Read | Signal | Luck |
|---|---|---|
| A noise winner's margin over the prior, at the positions after it was chosen | Holds | Regresses to zero |
| How often the prior itself wins | Falls below 1 and stays there | Stays near 1 on later positions |
| Margin against N | Saturates (a few real basins found) | Grows like `√(ln N)` with no change on held-out positions |
| Fast-off probe (Section 7) with the noise candidates on | Bits lost when they are removed | No bits lost |

**Where the noise comes from.** The same choices as 4a, plus one: perturbations of
the fast weights themselves (Gaussian in the write gate or decay, or a random
low-rank addition), which is the cheapest and keeps every candidate a variant of
the same rule. Off-distribution noise is fine here, unlike in 4a, because a
candidate that is merely strange will lose the judgment; the judge, not the
noise distribution, decides what counts.

**Relation to the rest of this repo.** error_maximization.md is the same
principle outside the model: sample wide, judge exactly, keep the less wrong,
with a random arm as the noise floor. This section is that idea moved inside the
forward pass, with the network's own Siamese comparison playing the exact
judge. Section 4a's noise pass becomes the floor every candidate has to beat.

---

## 4c. Constant blend weights: no choice, no curse

Raised the same day as an answer to 4b's winner's curse: make the blend weights
constants, not learned and not judged. The model then never chooses how its
candidates are mixed, and cannot learn to predict which mix applies to which
input. Later, the developmental blend `W_slow + α ⊙ W_fast` could come in with
`α` held at a small constant, so the fast weights can never dominate.

**What it removes.** Best-of-N needs a choice; with none, there is no curse.
But the choice was also the selection, so this is no longer evolution inside
the pass. Information can then enter only through training: the slow weights
and the fast-write rule learn, by the ordinary loss, to work under a mix they
cannot steer. Constant mixing over random candidates is a known family
(dropout, noise injection, fixed-ratio mixing such as mixup), which acts as a
regularizer: the mix averages the noise toward its mean.

**What it buys.** A capped fast path is a stability guarantee. If the fast read
has a bounded gain and `α` is a small constant, the block's Lipschitz constant
moves by at most about `α` times that bound, so a contracting solve stays
contracting. That is the DEQ failure (contraction climbing toward 1) ruled out
by construction, not watched for.

**As a control.** A constant `α` is the natural first arm for Section 7: it
asks whether the fast path helps at all when it is not allowed to grow, before
the learned `α` and the judge are let in. If the constant arm and the learned
one end up equal, the learning bought nothing; if the learned `α` drifts far
past the constant, the model wanted more plasticity than the cap allows.

**Open:** which constant. A per-run value is a hyperparameter this repo avoids,
so the cap should come from the block itself (for example, set from the fast
read's measured gain so the bound above holds), not from a flag.

---

## 4d. Every weight mirrored: a harmonic field over weight space

Raised 2026-12-12 from the paper's claim "that the geometry a model is allowed
to represent, not its size, determines the patterns accessible to it during
finite training". The proposal: every slow parameter is mirrored by a fast
weight that modulates it during the forward pass. The slow weights are the
foundation; the fast weights let the model express new geometry on every pass,
and the K frequency components turning in unison contort the fast weights into
whatever arrangement the downstream computation needs.

**What already does this.** Input-dependent weights are in every transformer.
Attention builds a new mixing matrix from the input on each pass, and linear
attention is literally a fast-weight programmer (Schlag, Irie and Schmidhuber,
2021). Gating is per-token weight modulation in disguise:
`W (x ⊙ g(x)) = (W diag(g(x))) x`, so a GLU rescales every column of its output
matrix for every token. FiLM does the same with feature-wise scale and shift.
Hypernetworks, gating, attention and FiLM are one family, multiplicative
interactions, `y = W(x) x` (Jayakumar et al., 2020). "Novel geometry on every
pass" is therefore true of attention already; the exact phrase is
input-dependent geometry. After training, slow weights plus the fast-weight
generator are still one fixed function of the input. Fast weights change which
functions are cheap to compute and to find, not which functions exist. (Praxis's
default dense block is `GatedLinearMLP`; beta and the byte-latent runs use
`ffn_type: mlp`, so their only multiplicative interaction is attention.)

**Two limits on mirroring every parameter.**

- *Cost.* An unstructured fast copy of a `D × D` matrix is `D²` numbers per
  token per matrix, and a generator producing them from a `D`-wide state needs
  on the order of `D³` parameters. Any workable version is low-rank or
  otherwise structured.
- *Information.* The fast weights at token t are computed from the context, so
  they hold nothing the context did not. What the bound allows is computation:
  the same information laid out so later layers can use it more cheaply. That
  is self_edit.md's bound, and the reason a fast path can lose to attention.

**The harmonic form.** Write the fast part of a weight matrix as a field over
its (row, column) indices instead of over (position, feature):

```
W(x) = W_slow + ΔW(x),     ΔW(x) = Σ_k a_k(x) B_k
B_k[i, j] = cos(ω_k^r i + ω_k^c j + φ_k)        (frozen lattice, Weyl phases)
```

The slow weights are the static grid, the bias axis. The amplitudes `a_k(x)`
are the input-conditional delta, the variance axis. This is the paper's split,
moved from the head into every layer, and it is the "foundation plus
modulation" picture stated exactly. HyperNEAT already generates weights as a
function of their coordinates, often through periodic functions, but evolved
once and static; FourierFT (Gao et al., 2024) fine-tunes `ΔW` through a few
spectral coefficients, but once per task. Amplitudes that change per token look
like the new combination (from memory, not searched).

**It is cheap, and it reduces to something familiar.** Each `B_k` has rank at
most 2, because `cos(a + b) = cos a cos b - sin a sin b`. With `K` components,
`ΔW` has rank at most `2K`, and

```
ΔW(x) x = U (ã(x) ⊙ Vᵀ x)
```

where `V` holds the column sinusoids `cos(ω_k^c j)`, `sin(ω_k^c j)` (`D × 2K`),
`U` the row sinusoids with their phases, and `ã` the amplitudes paired with
signs. That costs `O(K D)`, or `O(D log D)` through an FFT when the frequencies
sit on the lattice. Written out, it is a gated layer whose two projections are
a frozen Fourier basis instead of learned matrices. **The mechanism is a gate;
what is new is the frozen basis.** Whether a fixed harmonic basis for the gate
makes useful functions easier to reach than learned projections of the same
rank is exactly the paper's sentence, tested in weight space. The counting
proposition carries over: `K` amplitudes at a fixed resolution address
exponentially many `ΔW`, with its caveats intact (any distributed code does
the same, and under a decaying envelope with bounded amplitudes capacity
saturates in `K`).

**Inside the solve.** In an equilibrium loop the amplitudes can be recomputed
from each loop's state, so the weights develop across the solve at a cost of
`K` numbers per position per loop. That is a cheaper candidate for Section 7's
branch than a bank of four delta-rule scans. It also answers part of 4c's open
question: `||ΔW||₂ ≤ Σ_k |a_k| ||B_k||₂`, and the `||B_k||₂` are fixed at
initialization because the basis is frozen. A cap on the amplitudes therefore
bounds the block's Lipschitz change exactly, and the cap comes from the block's
own basis, not from a flag.

**The comparison that decides it.** At equal rank and compute: (i) the harmonic
modulation, frozen `U` and `V`, learned `a(x)`; (ii) the same layer with
learned `U` and `V`, a plain low-rank gated adapter; (iii) neither. Arm (ii) has
`4KD` more parameters, and that difference is the point of a frozen basis, so
the result is reported at equal rank with the parameter counts beside it. The
reads: amplitude RMS (is the path used), Hoyer concentration of `a` across `k`
(is the spectrum spread or collapsing), the code-shape probe (does the frozen
basis move where the code lands), and a fast-off probe as in Section 7.

---

## 5. A variant closer to biomorphs: offspring per loop

The bank in Section 2 is K fixed rules. Biomorphs work differently: one parent,
K offspring each differing by one mutation, the selector picks one, and it
becomes the next parent. In a solve that reads:

- the parent is the current fast weight (carried across loops, so this variant
  needs the carry the bank does not);
- the offspring are the parent plus K learned perturbation directions (the
  mutations), scaled by a learned step;
- the judge of Section 4(c) picks softly; the blend is the next parent.

Each loop is then a generation, and the solve is cumulative selection: retained
small steps, judged against the prefix, until the parent stops changing. The
fixed point is where selection no longer moves it, a stable point of development
under selection. It is the literal version of the paper's Section 8.6, inside
one forward pass. It costs more than the bank and has more ways to fail, so it
comes second.

---

## 6. What Praxis already has

- `praxis/attention/gated_delta.py`: `chunk_gated_delta` and
  `recurrent_gated_delta`, a pure-PyTorch delta-rule scan. A candidate's fast
  weight is one of these with its own projections; no new kernel is needed.
- `praxis/memory/` (Titans): fast weights grown by a test-time gradient, and the
  MAG surfacing, a learned gate between memory and attention.
- `--halting-type equilibrium` (`praxis/halting/equilibrium.py`): the solved
  loop, Jacobian-free backward, and the residual, contraction and
  settled-position reads. byte-latent-m is the base.
- `praxis/activations/loop_history.py` (byte-latent-o) and `--kv-mixing
  loop_history` (byte-latent-n): the precedents for state across loops, a
  zero-init gain so step 0 equals -m, and per-forward clearing so no solve reads
  another's state.
- SMEAR routing: parameter-space blends chosen by a router, the shape of the bank
  selection.
- switching_equilibria.md: K functions and a jump rule. Its triggers are
  convergence signals; this note's judge is a prediction signal, and the two
  could share a bank.

---

## 7. byte-latent-p, if this goes ahead

One run, one change against byte-latent-m, with the controls taken as in-run
reads, not extra arms.

**The change:** a fast-weight branch in the solved block, as one profile (for
example `--fast-weights siamese_bank`).

- **Branch:** parallel to the block's FFN, `y = MLP(x) + α ⊙ Σ_c w_{c,t} r_{c,t}`,
  where `r_{c,t}` is candidate c's delta-rule read at position t.
- **`α`:** one weight per output channel, zero-init, so step 0 is exactly -m.
  Per-channel, not per-connection: a per-element `α` inside the read breaks the
  linear-attention factoring and would materialize a `d × d` matrix per
  position. The per-connection form is a later, smaller test (Section 8).
- **Bank:** K = 4 candidates, each with its own key, value, query, write-gate
  and decay projections into a small head (width 32 to 64).
- **Development:** the reads are recomputed at every loop of the solve from
  that loop's state, with no carry across loops (Section 2: the carry is erased
  at the fixed point, and only the offspring variant needs it).
- **Judge:** Section 4(c), with a learned temperature.
- **Gradient:** under -m's Jacobian-free solve only the last loop has a graph;
  `α`, the rules, `g` and `τ` learn there.
- **Params:** roughly 0.2M on -m's ~4.49M (four small projection sets, `g`,
  `α`). Cost: K delta-rule scans per loop, about 7 loops a solve at -m's
  settling.

**Reads (Research tab), each one a control:**

| Read | What it tells |
|---|---|
| `α` RMS | Whether the fast path is used. Near zero throughout = the model declined development; stop there. |
| Judge spread | Standard deviation of scores across candidates. Near zero = collapsed judge, and the bank is a plain average. |
| Selection entropy | `log K` = no selection. Falling = the judge is choosing. |
| Candidate share | Whether one rule wins everywhere (the bank is really one fast weight) or rules specialize by position or content. |
| Fast-off probe | Every 16th step, re-solve the batch with `α = 0`. The bits difference is the in-run ablation of the whole branch. |
| Shuffled-judge probe | Same batch, scores permuted across candidates. Bits lost here and not in the fast-off probe = what the judge adds over the bank. |
| -m's equilibrium reads | Converged rate and contraction. A fast path that unsettles the solve shows here first. |

---

## 8. Tests, cheapest first

1. **byte-latent-p as above.** Decided by `α` first, then the two probes.
2. **If the bank helps and the judge does not** (fast-off costs bits, shuffled
   judge does not): the result is a delta-rule memory inside a DEQ, and the
   Siamese part is unearned. Keep the branch, drop the judge.
3. **The offspring variant** (Section 5), only if the judge earns its place.
4. **Per-connection `α`** on a small dense block (the true differentiable
   plasticity form), only if per-channel `α` shows life.
5. **Harmonic weight modulation** (4d), as an alternative branch for -p or
   its own arm: frozen-basis against learned-basis gating at equal rank.

---

## 9. Open questions

- **Redundancy with attention.** self_edit.md measured prefix-fit edits on
  frozen gpt2-1 at about -0.05 bits/token, against -0.16 to -0.44 from the same
  tokens given as context. That arm was plain SGD, a baseline and not a ceiling
  for a learned programmer, but it is the result to beat: a fast path the
  attention already covers will show `α` near zero.
- **Stability.** A fast path changes f, and DEQs lose their fixed points when
  contraction climbs toward 1 (Jacobian regularization, arXiv:2106.14342, is the
  published fix, not built). The converged rate is the guard.
- **The target.** The next patch's trunk input is the cheapest grounded target.
  The next byte, or a patch two ahead, would judge different things. Which one
  lets `g` stay a prediction judge is an empirical question.
- **Hard selection.** A learned temperature could drive `τ` toward zero and
  harden the pick, making the solve's map discontinuous. Watch `τ` against the
  converged rate.
- **Sharing with switching_equilibria.** One bank could serve both: the
  convergence trigger says *when* to switch, and the Siamese judge says *to
  which*.

---

## Sources

- Bai, Kolter and Koltun, Deep Equilibrium Models, arXiv:1909.01377.
- Ba et al., Using Fast Weights to Attend to the Recent Past, arXiv:1610.06258.
- Behrouz et al., Titans: Learning to Memorize at Test Time, arXiv:2501.00663.
- Bromley et al., Signature Verification using a "Siamese" Time Delay Neural
  Network, NeurIPS 1993.
- Chen and He, Exploring Simple Siamese Representation Learning,
  arXiv:2011.10566.
- Dawkins, The Blind Watchmaker, 1986 (biomorphs).
- Fung et al., JFB: Jacobian-Free Backpropagation for Implicit Networks,
  arXiv:2103.12803.
- Gao et al., Parameter-Efficient Fine-Tuning with Discrete Fourier Transform
  (FourierFT), arXiv:2405.03003.
- Grill et al., Bootstrap Your Own Latent, arXiv:2006.07733.
- Gutmann and Hyvarinen, Noise-Contrastive Estimation, AISTATS 2010.
- Ho and Salimans, Classifier-Free Diffusion Guidance, arXiv:2207.12598.
- Ha, Dai and Le, HyperNetworks, arXiv:1609.09106.
- Hinton and Plaut, Using Fast Weights to Deblur Old Memories, 1987.
- Jayakumar et al., Multiplicative Interactions and Where to Find Them, ICLR
  2020.
- Li et al., Contrastive Decoding, arXiv:2210.15097.
- Miconi, Clune and Stanley, Differentiable Plasticity, arXiv:1804.02464.
- Miconi et al., Backpropamine, arXiv:2002.10585.
- Mordvintsev et al., Growing Neural Cellular Automata, Distill 2020.
- Perez et al., FiLM: Visual Reasoning with a General Conditioning Layer,
  arXiv:1709.07871.
- Rahimi and Recht, Random Features for Large-Scale Kernel Machines, NeurIPS 2007.
- Ramanujan et al., What's Hidden in a Randomly Weighted Neural Network?,
  arXiv:1911.13299.
- Salimans et al., Evolution Strategies as a Scalable Alternative to
  Reinforcement Learning, arXiv:1703.03864.
- Sanchez et al., Stay on Topic with Classifier-Free Guidance, arXiv:2306.17806.
- Schlag, Irie and Schmidhuber, Linear Transformers Are Secretly Fast Weight
  Programmers, arXiv:2102.11174.
- Schmidhuber, Learning to Control Fast-Weight Memories, Neural Computation
  1992.
- Stanley, D'Ambrosio and Gauci, A Hypercube-Based Encoding for Evolving
  Large-Scale Neural Networks (HyperNEAT), Artificial Life 2009.
- Sun et al., Learning to (Learn at Test Time), arXiv:2407.04620.
- Yang, Kautz and Hatamizadeh, Gated Delta Networks, arXiv:2412.06464.
