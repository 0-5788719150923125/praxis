# Phase draws: structured noise from the harmonic head, picked by a learned judge

> Status: **idea, nothing built** (2026-12-16). Opened from a conversation that
> started with why regression is called regression (Galton's "regression towards
> mediocrity": the best linear guess always lands closer to the mean than its
> input) and turned to whether any objective pushes away from the mean instead.
> Curiosity, novelty search and optimism under uncertainty all do, and all of them
> are captured by pure noise (the noisy TV problem) unless something filters it.
> The question became whether the harmonic head's frozen Weyl phases could supply
> a structured noise that is less random than static and learnable, and whether a
> Siamese network could judge good draws from bad ones on a run with no odtrta
> (beta, `harmonic_conditional` with equilibrium halting, odtrta off). Prior art
> below is from memory and was **not searched**; search before building.
>
> Siblings: [sampled_passes.md](sampled_passes.md) (the harmonic head as
> drawn-once quasi-Monte Carlo random features; noise as variation left open),
> [developmental_weights.md](developmental_weights.md) (Section 4c, the prefix
> judge this note extends), [error_maximization.md](error_maximization.md)
> (variation plus selection; the random arm as the noise floor).

---

## 1. Where this lands

| Question | Short answer |
|---|---|
| Are frozen Weyl phases noise? | No. They carry zero bits: `2*pi * frac(f_t*pi + f_d*e)` is the same every run. They are a low-discrepancy (quasi-random) set, whose property is even coverage with no clumps or repeats. A model can memorize them completely, so learning progress on them reaches zero. |
| Is the pattern non-local? | Yes. Each cell is a plane wave over the whole `(t, d)` grid, so one amplitude moves every position. It lives outside the weights (no parameter, no table) and is computed in every forward pass; only its learning is skipped. |
| Where is the structured noise? | Keep the amplitudes learned and redraw the phases. The result is colored noise whose spectrum is learned: the amplitudes (second-order statistics) are learnable and stable across draws, each draw's phases are not. With the head's `1/f^alpha` decay, random phases give pink noise. |
| Why does it escape the noisy TV? | The run drew the phases, so it knows exactly how many bits of noise it injected. Error above that floor is learnable; error at the floor is known and can be subtracted. |
| Can a Siamese network judge the draws? | Yes, if its labels come from data the draws cannot change. On text the next token is a free, exact label on every position. |
| Does selection add information? | No. At inference the judge holds only the prefix and the weights. Keeping 1 of K draws steers by at most `log2 K` bits per position (3 bits at K = 8). It buys computation: a search over fields one pass would not try. |

---

## 2. Prior art (check before building)

- **Low-discrepancy sequences** (Weyl 1916; Kronecker, Halton, Sobol): quasi-Monte
  Carlo error falls near `1/N` where random sampling gives `1/sqrt(N)`.
- **Random Fourier features** (Rahimi and Recht, 2007): the head is their
  deterministic, drawn-once version.
- **Phase-randomized surrogate data** (Theiler et al., 1992): keep a signal's
  Fourier amplitudes, randomize its phases, and get noise with the same spectrum and
  autocorrelation. This is the construction in Section 3, applied to a learned
  spectrum.
- **1/f noise in music** (Voss and Clarke, 1975): between white noise (nothing
  predictable) and brown noise (almost all predictable); partly predictable, never
  fully.
- **Phase carries structure** (Oppenheim and Lim, 1981): swap the phase spectra of
  two images and each looks like the image whose phases it got. Frozen phases fix
  where structure can sit; redrawn phases move it.
- **Curiosity and the noisy TV**: ICM (Pathak et al., 2017), RND (Burda et al.,
  2018). **Learning progress** (Schmidhuber, 1991 onward) rewards the drop in
  prediction error, which noise never gives.
- **Multiple Choice Learning** (Guzman-Rivera et al., 2012); **stochastic MCL**
  (Lee et al., 2016); multiple hypotheses (Rupprecht et al., 2017): K outputs
  trained on the minimum loss across them spread over the modes of the target
  instead of collapsing to its mean; a selector then imitates the oracle pick.
- **Seed conditioning** (Nagarajan et al., 2025): a random, meaningless prefix
  makes greedy decoding about as diverse as temperature sampling. A phase draw is a
  seed with a spectrum.
- **Siamese networks** (Bromley et al., 1993); **SimSiam** (Chen and He, 2021):
  collapse to a constant, fixed by a stop-gradient on one branch.

Not found from memory: random phases over a learned spectrum used as a model's own
variation source, with the injected entropy used as an exact noise floor.

---

## 3. The idea, stated exactly

**Draws.** `_spectrum_2d` in `praxis/classifiers/harmonic.py` builds
`spec = decay * exp(i * phase)` with Weyl phases; the field multiplies it by the
learned `amplitudes`. A draw replaces the phase with `phase + 2*pi*u`, `u` uniform
per cell, drawn from a per-step seed. The decay and the amplitudes are untouched,
so every draw has the same power spectrum. Draw 0 keeps `u = 0`: the frozen Weyl
field stays the reference.

Variants, cheapest first:

1. **Per-cell offsets**, as above: a full surrogate.
2. **A global shift** `phase + 2*pi*(f_t * s_t + f_d * s_d)`: by the shift
   theorem this translates the field in `(t, d)`. Two random numbers per draw; the
   smallest search space and the easiest to read.
3. **Offsets on a few bands**: redraw only the cells above some frequency, so the
   coarse field stays fixed and the fine texture varies.

**Cost.** K draws are K evaluations of the head over a shared trunk. The separable
field evaluation is cheap next to the trunk, so small K (4 to 8) fits beta's four
ARM cores; K = 64 does not.

---

## 4. The judge

**Prefix judge** (developmental_weights.md 4c). Score each draw by how well it
predicted positions already seen, through a shared tower with a stop-gradient on
the target, as a causal running cosine. No auxiliary loss. The catch: it rewards
the draw that best explained the past, so it is conservative and lags wherever
the text changes direction. It is a regression-to-the-mean judge.

**Future judge** (the proposal). At training time the continuation is known, so
the label is exact: of draws `a` and `b`, which lowered the loss on the true next
tokens. A Siamese ranker `r` embeds the hidden state with each draw's field read
through shared weights and predicts the winner from the prefix alone.

- **Inputs detached.** The ranker's loss reaches only its own weights, so nothing
  weighs it against the language-model loss and there is nothing to tune.
- **Pair shape.** The same both-sides-in-one-microbatch shape as
  `praxis/policies/preference.py` (`pair_ids`).
- **Training the head: winner-takes-all.** The language-model loss is taken on the
  oracle-best draw, so only the winning field sends gradient to the amplitudes.
  The amplitudes then learn a spectrum whose random draws include a good one.
  Conjecture, untested: this favors spectra with spread, since a spectrum
  concentrated in a few cells gives draws that barely differ.
- **Inference.** The ranker picks the draw; the gap between its pick and the
  oracle's is the train/test mismatch, read every validation.

**Gaming.** A learned judge is exploited under pressure. Here the candidates
differ only in phases, a small, fixed space, which leaves little to exploit.

---

## 5. Reads (in-run, no extra arms)

| Read | Meaning |
|---|---|
| picked-draw loss minus mean-draw loss | what the judge buys |
| oracle-draw loss minus mean-draw loss | the ceiling a perfect judge would reach |
| draw-0 loss minus mean-draw loss | whether the frozen Weyl field is better than a random draw of the same spectrum |
| ranker pair accuracy against 50% | whether the judge learned anything |
| spread of loss across draws, per position | how much the phases matter where; near zero means the field is ignored |
| participation ratio of the amplitudes | whether winner-takes-all spreads the spectrum (Section 4 conjecture) |

A collapsed judge is visible: its pick does no better than a random draw.

---

## 6. Open questions

- Does the draw-0 read separate the Weyl phases from any random phases at all? If
  not, the specific seeding is decoration and the spectrum is what the head learned.
- Is the oracle gap large enough to be worth a judge? If the loss spread across
  draws is tiny, the field is too weak for selection to matter (see the 12-12 audit:
  the field once sat at about 0.7%).
- Should draws condition on the input-conditional delta of
  `harmonic_conditional`, or only on the static field?
