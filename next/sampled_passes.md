# Sampled passes: many noisy passes per token, in a model too small to need one

> Status: **idea, nothing built** (2026-12-11). Opened from a question about
> the paper's target: if the research points at scale as the bias of large
> language models, is there precedent for building far smaller - teeny-tiny
> models, possibly swarms of them? Tiny models have little representational
> capacity, but inference need not be one pass per token. What if a tiny model
> ran many passes over the same text with injected noise (samples), and the
> result for each token were an average over that distribution? The hope was
> that harmonics, or interference patterns, could be encoded by capturing many
> samples for every token generated. Prior art below is from memory and was
> **not searched**; search before building.
>
> Short answer: tiny models with many passes are well established and work
> (TRM, HRM, DEQs, and Praxis's own equilibrium runs). Averaging one model over
> input noise is also established, but it cuts against harmonics: the average is
> the model convolved with the noise, which is a low-pass filter, so it removes
> the high-frequency detail interference lives in. The precise form of
> "encode the harmonics by sampling" is random Fourier features, where the
> samples vary the frequencies, not the input - and Praxis's harmonic head
> already is that construction, with the samples drawn once, deterministically,
> instead of per token. What is left that might be new is a readout of the
> samples' spread rather than their mean, and noise as variation for selection
> rather than averaging.
> Siblings: [forced_computation.md](forced_computation.md) (capacity paid in
> computation, the thesis this tests), [world_models.md](world_models.md) (the
> swarm), [developmental_weights.md](developmental_weights.md) (4a and 4b: a
> noise pass as a judge's floor, noise as variation a judge selects from),
> [error_maximization.md](error_maximization.md) (best-of-N with an exact
> judge), [switching_equilibria.md](switching_equilibria.md) (the DEQ loop).

---

## 1. Where this lands

| Question | Short answer |
|---|---|
| Is there precedent for building tiny on purpose? | Yes. TRM (about 7M parameters, two layers, recursed) beat large LLMs on ARC-AGI and Sudoku; HRM (27M) came just before it. TinyStories showed models under 10M write fluent English on a narrow distribution. Praxis itself runs near a million parameters by design. |
| Many passes per token instead of one? | Established: Universal Transformers, DEQs, TRM. Beta already runs one block to equilibrium, up to 32 passes per position. Those passes are deterministic. |
| Swarms of tiny models? | PEER (a million single-neuron experts, which Praxis has), mixtures of experts, ensembles, and the hivemind swarm Praxis already runs. |
| Does averaging over noise add capacity? | Not for one model: the average is a smoothed copy of the same function (Section 4.1). Not for many models either: an averaged swarm is one wider model (Section 4.3). |
| Can sampling encode harmonics? | Yes, if the samples vary the basis: averaged random sinusoids converge to a kernel whose spectrum is the sampling distribution (Section 5.1). Praxis's harmonic head is the deterministic, drawn-once version. |
| What might be new? | Reading the spread of K samples rather than their mean (5.2), and noise as variation a judge selects from (5.3). Both have deterministic shortcuts that must be beaten. |

---

## 2. The idea, stated exactly

A tiny model `f_θ` maps a context to a state. For each token, run it `K` times
with noise `ε_k ~ q`, injected at the input, at a hidden layer, or into the
weights, and form a readout `R` over the samples:

```
h_k = f_θ(x; ε_k)        k = 1..K
y   = R(h_1, ..., h_K)
```

Four variants, which turn out to behave very differently:

- **(a) Mean readout.** `R` is the average. The conversation's first form.
- **(b) Spread readout.** `R` sees the samples' dispersion: moments, or the
  spectrum across samples, not only the mean.
- **(c) Basis sampling.** The noise is not on the data but on the features:
  each pass draws its own frequencies and phases.
- **(d) A swarm of distinct models.** `K` different small models in place of
  one model with `K` noise draws.

---

## 3. Prior art, closest first (from memory, not searched)

- **Tiny recursive models.** TRM (Jolicoeur-Martineau, 2025) and HRM (Wang et
  al., 2025): a small network iterated many times on its own state. Universal
  Transformers (Dehghani et al., 2019) and DEQs (Bai, Kolter and Koltun, 2019)
  share weights across depth or solve for a fixed point. All are
  deterministic: depth from repetition, not from sampling.
- **Tiny language models.** TinyStories (Eldan and Li, 2023). The BabyLM
  challenge limits data, not size, and is a neighbor rather than a precedent.
- **Averaging stochastic passes.** MC dropout (Gal and Ghahramani, 2016) reads
  dropout at test time as approximate Bayesian averaging; deep ensembles
  (Lakshminarayanan et al., 2017). Both mainly improve calibration and
  likelihood, not capacity.
- **Averaging over input noise.** Randomized smoothing (Cohen, Rosenfeld and
  Kolter, 2019): the classifier averaged over Gaussian input noise, for
  certified robustness. Its whole point is that the smoothed function is
  smoother.
- **Sampling many outputs.** Self-consistency (Wang et al., 2022): sample many
  reasoning chains, vote on the answer. Diffusion models: many noisy passes
  produce one sample.
- **Noise that adds resolution.** Dither (Roberts, 1962; Lipshitz, Wannamaker
  and Vanderkooy, 1992) and stochastic resonance (Benzi et al., 1981;
  Gammaitoni et al., 1998): noise before a threshold or quantizer, then
  averaging, recovers signal below the step.
- **Sampling a basis.** Random Fourier features (Rahimi and Recht, 2007):
  averaged random sinusoids approximate a shift-invariant kernel, by Bochner's
  theorem. Quasi-Monte Carlo features (Yang et al., 2014) replace the random
  draws with low-discrepancy ones and converge faster.
- **Swarms of tiny experts.** PEER (He, 2024), mixtures of experts generally.

---

## 4. Three results that bound it

### 4.1 Averaging one model over input noise is a low-pass filter

With additive noise on the input, the mean readout is

```
E[f(x + ε)] = (f * p_ε)(x)
```

the function convolved with the noise density. In frequency, each component of
`f` is multiplied by the noise's characteristic function; for Gaussian noise of
scale `σ`, a component at frequency `ω` is scaled by `exp(-σ²ω²/2)`. Low
frequencies pass and high ones are suppressed. Interference patterns, the
fine structure the paper attributes to superposed components, sit at the
high-frequency end, so variant (a) removes exactly what the idea hoped to
capture. The same holds layer by layer when the noise enters a hidden state:
whatever function consumes the noisy state is averaged into a smoother one.

The average is also a deterministic function of `x`. Sampling is only a Monte
Carlo estimator of it, and estimating it with `K` passes costs `K` times the
compute of computing `f` once.

### 4.2 The exception is a coarse model, and it is expensive

If `f` is a staircase - quantized, thresholded, or so small that its outputs
take few distinguishable values - noise works as dither. With uniform noise one
step `Δ` wide, the mean of a uniform quantizer's output equals its input
exactly, so averaging recovers resolution below the step. That is the real
grain of truth in the idea.

The rate is poor. The average of `K` dithered samples has error on the order of
`Δ / √K`, so `K` samples buy about `½ log₂ K` bits of precision. Each extra bit
costs four times the samples. That is the expensive direction: the scaling
conjecture's favorable side spends `log N` components to address `N`
configurations, while dither spends `K` passes for `log K` bits. It is the same
answer the 2026-12-06 discussion of storing information in tiny differences
reached: precision bought by repetition is compute, paid at an exponential rate.

### 4.3 An averaged swarm is one wider model

`K` distinct small models averaged, `Σ_i w_i f_i(x)`, is a single model `K`
times as wide, with block-diagonal weights and a fixed output mix. It holds no
capacity beyond its total parameter count. Routing (a mixture of experts)
changes how much compute each token spends, not what the parameters can
represent. What a swarm does buy is engineering: distribution, asynchrony,
fault tolerance - the case [world_models.md](world_models.md) makes, which does
not depend on a capacity argument.

---

## 5. Where the idea has room

### 5.1 Variation in the basis, not on the data: random features

Draw frequencies `w ~ p(w)` and phases `b ~ U[0, 2π]`, and average products of
random sinusoids:

```
E_w,b[ 2 cos(w·x + b) cos(w·y + b) ] = k(x - y),    p(w) = spectrum of k
```

This is the precise version of "encode the interference patterns by sampling":
the sampling distribution is the spectrum, and the average is the kernel it
defines. It works where 4.1 fails because the noise moves the basis, not the
input, so nothing is smoothed away; the samples are the components.

Praxis's harmonic head is already a fixed-feature model of this family. It
uses a frequency lattice where random features draw `w`, frozen
Weyl-equidistributed phases where they draw `b`, and learned amplitudes on top.
That is a deterministic, low-discrepancy choice of the samples that random
features draw at random, made once at initialization. Quasi-Monte Carlo
features converge faster than random ones (error near `1/K` against `1/√K`), so
resampling the basis per token would be the slower estimator of the same
object, at `K` times the cost.

The one version not already covered is an **input-conditional** sampling
distribution: a spectrum `p(w | context)` drawn from per token. That is the
paper's variance axis - the input-conditional delta over the static grid -
reached by sampling rather than by a learned modulation. Whether sampling it
ever beats computing it is the open question; nothing above says it can.

### 5.2 Keep the spread, not the mean

The paper already makes the general point in its "which variance" subsection:
a readout that takes the expectation discards the spread, however carefully the
spread was built. `K` samples per token carry more than their mean. For small
isotropic noise, though, the spread has a closed form:

```
Var[f(x + ε)] ≈ σ² ||∇f(x)||²
```

the local sensitivity of the model, which one Jacobian-vector product estimates
without sampling. So a spread readout is worth sampling only where that
shortcut is unavailable: discrete or non-differentiable steps, noise large
enough that the linearization fails, or noise in the weights rather than the
input. Large noise is the interesting regime and the one where 4.1 bites
hardest.

### 5.3 Noise as variation a judge selects from

Instead of averaging the samples, pick among them. That is
[developmental_weights.md](developmental_weights.md) 4b, and it inherits that
section's winner's curse: the best of `K` noisy candidates is biased upward by
luck, and the bias grows with `K`. Selection changes the question from "what
does the average know" to "can the model tell which sample is better", which
is the question a judge exists to answer.

---

## 6. What Praxis already has

- **Many passes per token**: the equilibrium loop (byte-latent-m and later;
  beta runs it), deterministic.
- **A drawn-once sampled basis**: the harmonic head's frozen phases and
  lattice, on runs that build one (no current byte-latent run does).
- **Periodic units**: Serpent, which learns its frequencies per feature.
- **Tiny experts**: PEER.
- **A swarm**: hivemind remote experts, voted stochastically.
- **The scale**: near a million parameters, where capacity cannot come from
  count ([forced_computation.md](forced_computation.md)).
- **A read for where the code lands**: the code-shape probe
  (`praxis/metrics/code_probe.py`), which would show whether sampled passes
  move a run's code toward local or distributed.

---

## 7. Tests, cheapest first

Every comparison is **compute-matched**: `K` noisy passes against the same model
at `K` times the width, and against `K` deterministic loops. Without that
control, any gain is the extra compute, which the DEQ already spends.

1. **Toy, minutes.** A tiny MLP fit to a 1-D target with high-frequency
   structure. Arms: one pass; `K` noisy-input passes with mean readout; `K`
   times the width; `K` loops; random features resampled per pass; the same
   features drawn once (frozen, low-discrepancy). Predictions, so a miss is
   visible: mean readout loses high-frequency fit as `σ` grows (4.1); frozen
   features match or beat resampled ones at equal `K` (5.1).
2. **Dither toy, minutes.** Quantize the toy model's output to a few levels.
   Mean readout over `K` dithered passes should improve by about `½ log₂ K`
   bits and no faster (4.2).
3. **In-run read, no training change.** At validation, on a trained run, score
   the mean over `K` noisy passes against the single pass on the same rows. The
   control is calibration: the single pass at its best-fit temperature on those
   rows. A gain that survives temperature fitting is something averaging added;
   one that vanishes was calibration, as MC dropout's mostly is. This fits the
   one-run rule, since it reads an existing run and changes nothing about it.
4. **Spread readout, only if 1-3 leave room.** A trained readout over `K`
   samples' moments, against the same readout fed the Jacobian-norm shortcut
   (5.2).

---

## 8. Open questions

- Is there a noise placement (weights, hidden state, phases) where the mean
  readout is not a smoothing of something computable once?
- Can an input-conditional spectrum be sampled more cheaply than it can be
  computed (5.1)? Random features win when the kernel is expensive and the
  features are cheap; inside a network the delta is a small learned map, and
  the comparison may never favor sampling.
- Does large-noise spread carry information a Jacobian cannot, on text, at
  this scale?
- Is the swarm worth building for capacity at all, or only for distribution
  (4.3)?

---

## Sources

From memory, not searched:

- Bai, Kolter, Koltun (2019), Deep Equilibrium Models.
- Benzi, Sutera, Vulpiani (1981), stochastic resonance; Gammaitoni, Hänggi,
  Jung, Marchesoni (1998), review.
- Cohen, Rosenfeld, Kolter (2019), Certified Adversarial Robustness via
  Randomized Smoothing.
- Dehghani et al. (2019), Universal Transformers.
- Eldan, Li (2023), TinyStories.
- Gal, Ghahramani (2016), Dropout as a Bayesian Approximation.
- He (2024), Mixture of A Million Experts (PEER).
- Jolicoeur-Martineau (2025), Less is More: Recursive Reasoning with Tiny
  Networks (TRM).
- Lakshminarayanan, Pritzel, Blundell (2017), deep ensembles.
- Lipshitz, Wannamaker, Vanderkooy (1992), Quantization and Dither: A
  Theoretical Survey; Roberts (1962), picture coding with pseudo-random noise.
- Rahimi, Recht (2007), Random Features for Large-Scale Kernel Machines.
- Wang et al. (2022), Self-Consistency Improves Chain of Thought Reasoning.
- Wang et al. (2025), Hierarchical Reasoning Model (HRM).
- Yang, Sindhwani, Avron, Mahoney (2014), Quasi-Monte Carlo Feature Maps for
  Shift-Invariant Kernels.
