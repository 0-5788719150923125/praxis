# Strokes over time: a head that emits a motion, not its frames

> Status: **idea, nothing built, nothing run** (2026-12-08). Opened from three
> observations made the same day. First: image and video models cannot paint.
> They produce grids of samples, with no brush, no stroke order and no
> momentum. Second: a half-remembered earlier thread about a model with no
> tokenizer, whose output is a point on a circle with spiral arms carrying
> "direction, magnitude and lag". That thread is
> [motor_channel.md](motor_channel.md) (2026-07-30), and its spiral had no lag in
> it. Third: a practical want from `../ghost-notes`, whose 3D animation would be
> served by a network that draws a line over time **within a single forward
> pass**. A fourth thought came the night before and is folded in as section 6:
> "causal pixels", where text written into an image makes the same pixels both
> causal and not.
>
> Short answer: for motion there is something usable. Direction, magnitude and
> lag are the parameters of one **stroke**, and a network that outputs a few
> strokes per pass has put time into the type of its output instead of into how
> often it runs. The pieces are all published. For language the two-scalar
> output head stays dead, and two smaller things carry over.
>
> Siblings: [vocabulary_on_a_loop.md](vocabulary_on_a_loop.md) (why a continuous
> target fails for tokens), [harmonic_koopman.md](harmonic_koopman.md) (frozen
> phases as a linear world), [text_diffusion.md](text_diffusion.md) (causality
> as a flag), [tiny_painters.md](tiny_painters.md) (unrelated despite the name:
> small models that render the dashboard).

---

## 1. Where this lands

| Piece of the idea | Status | Evidence |
|---|---|---|
| Models that draw with strokes | Known since 2013, not the mainstream | Graves; sketch-rnn; SPIRAL; Learning to Paint |
| A set of strokes from one forward pass | Known | Paint Transformer, 2021 |
| A stroke as (direction, magnitude, lag) | Known in handwriting science since 1995 | Plamondon's kinematic theory |
| A chunk of motion stored as frequencies, not samples | Known, recent | FAST, 2025; ACT before it |
| Two scalars in place of a vocabulary distribution | Dead | [motor_channel.md](motor_channel.md); finding 6 of [vocabulary_on_a_loop.md](vocabulary_on_a_loop.md) |
| A byte patch read as a stroke | Already built | byte-latent and Abstractinator runs |
| Causal pixels as a timestamp per element | Each case is known; one rule for all of them is tidy | Section 6 |
| **The frozen-phase harmonic field, read along time as a motion head** | **Not found, barely searched** | Section 10 |
| **A learned lag per joint on one shared gesture** | **Not found, barely searched** | Section 10 |

---

## 2. The observation it starts from

A painter makes a picture out of strokes. Each has a direction, a length, a
speed that rises and falls, and a place in the order: later paint covers
earlier paint. A raster model has none of these. Its output is a grid of
samples, and nothing in the grid *is* a stroke, has a velocity, or came before
anything else. Motion and layering are only implied by the training data, which
is why they break.

Two parts of that observation need correcting before building on it:

- **Stroke-based models exist.** [Graves 2013](https://arxiv.org/abs/1308.0850)
  generates handwriting as pen offsets.
  [sketch-rnn (Ha & Eck 2017)](https://arxiv.org/abs/1704.03477) draws.
  [SPIRAL (Ganin et al. 2018)](https://arxiv.org/abs/1804.01118) (the name is a
  coincidence) and
  [Learning to Paint (Huang et al. 2019)](https://arxiv.org/abs/1903.04411)
  drive a brush with reinforcement learning.
- **Video models are not frame-by-frame.** Current ones denoise a block of space
  and time together. The complaint survives anyway, because the block is still
  samples.

## 3. The idea, stated exactly

**The unit is a stroke: a bell-shaped pulse of velocity.**

```
v_k(t) = m_k * d_k * g((t - lag_k) / w_k)
p(t)   = p_0 + integral of sum_k v_k
```

`d_k` is a unit direction, `m_k` the distance covered, `lag_k` when the pulse
starts, `w_k` how long it lasts, and `g` a fixed bell. In 3D that is five
numbers a stroke. Strokes **overlap in time** and the path is their sum. A
curve is two overlapping strokes in different directions. Momentum is the tail
of one stroke still running while the next begins. Neither has to be learned as
a behavior. Both fall out of adding pulses.

**The head.** One forward pass outputs K strokes: `5K` numbers. Whatever draws
them evaluates `p(t)` at whatever times it likes. The network never sees a
frame rate.

**The periodic cousin, and where the spiral comes back.** For motion that
repeats (a walk, an idle sway), replace pulses with rotors:

```
z(t) = c * exp((s + i w) t)
```

One rotor is a point moving on a logarithmic spiral. `c` is complex: its length
is the magnitude, its angle is where on the turn the point starts, which is the
lag. The sign of `w` is the direction of rotation, and `s` winds it in or out.
A few rotors summed trace any smooth closed path (Fourier descriptors; Kuhl &
Giardina 1982). This is the "spiral arms with direction, magnitude and lag",
and it is a different use of the spiral from July's. There the spiral was a
**layout for symbols**, a place to point at, and pointing at categorical
targets with a continuous output failed. Here it is a **generator of motion**,
and the targets really are continuous: a near miss is a near miss.

**A body.** One gesture, and per joint three numbers: how much of it, turned
which way, how late. The hand trails the arm, the arm trails the chest. A
spiral arm is the same picture: the outside lags the inside.

**A painting.** Strokes that also carry width, pressure and color, composited
in order. The order is the layering.

## 4. What one pass allows and forbids

A pass emits a fixed count of numbers, N. What they mean decides everything.

- **As samples:** N/3 points in 3D at one frame rate. Motion between them is
  the interpolator's guess, and each point carries its own error, which shows
  as jitter.
- **As stroke parameters:** a continuous curve at any frame rate. Velocity and
  acceleration are exact derivatives of the formula.

**Forbidden.** More detail than N numbers describe: a sharp corner or a contact
needs more strokes. And reacting to anything that happens after the pass ran.
That limit is about information, not compute. The pass could not have known.
So a stroke is the unit of commitment, and reacting means another pass.

**Allowed.** Rendering as many frames as wanted, at no cost to the network. The
information is capped per pass. The frames are not.

**The order does not go away.** A painting is still a sequence of strokes. The
causal structure moves up one level: inside a stroke time is a formula, across
strokes it is a sequence.

**The catch.** When two different strokes are both right (pass it on the left,
or on the right), squared-error training draws their average, which goes
through the middle and is wrong. It is the same failure
[vocabulary_on_a_loop.md](vocabulary_on_a_loop.md) measured for tokens. The
known fixes: a mixture of outcomes (Graves), diffusion over the whole chunk
([Diffusion Policy, Chi et al. 2023](https://arxiv.org/abs/2303.04137)), or
discrete codes for the coefficients (FAST). So the output is a few scalars, but
the loss is not plain regression unless the conditioning fully determines the
motion.

## 5. Prior art, closest first

- **[Paint Transformer (Liu et al. 2021)](https://arxiv.org/abs/2108.03798).**
  The closest to "a painting from one pass". It treats painting as set
  prediction and predicts "the parameters of a stroke set with a feed forward
  network". Its strokes are static brush marks, with no timing.
- **Plamondon's kinematic theory (1995).** A hand does not steer point by
  point. It fires ballistic strokes, each a lognormal velocity pulse with a
  start and end angle, a distance, an onset time, a delay and a spread, and the
  pen path is their vector sum. A signature is a few dozen strokes (O'Reilly &
  Plamondon 2009). Section 3's unit is this one with a simpler bell.
- **[FAST (Pertsch et al. 2025)](https://arxiv.org/abs/2501.09747).** Robot
  action chunks compressed with a tokenizer "based on the discrete cosine
  transform", "reducing training time by up to 5x". The evidence that
  frequencies beat samples as an output format.
- **[ACT (Zhao et al. 2023)](https://arxiv.org/abs/2304.13705).** Predicts a
  chunk of future actions per pass, because single-step errors "compound over
  time". The evidence for committing to a stretch of motion at once.
- **[Human Motion Diffusion (Tevet et al. 2022)](https://arxiv.org/abs/2209.14916).**
  Whole-body motion as one denoised block. Samples again, but it handles the
  many-right-answers problem.
- **Animation practice.** Overlapping action and follow-through: parts of a
  body start and stop at different times. Done by hand or with springs, not as
  a network's output format as far as this note knows.
- **[SIREN (Sitzmann et al. 2020)](https://arxiv.org/abs/2006.09661)** and
  [CLIPasso (Vinker et al. 2022)](https://arxiv.org/abs/2202.05822). Neighbors:
  a network that *is* a function of a coordinate, and sketches optimized as
  curves.

## 6. Causal pixels

The thought: a single frame is not causal, but text written into it is read in
order, so pixels used to store text are causal and non-causal at once,
depending on context.

Painting gives the precise version. A finished painting is non-causal as an
image and causal as a process, and one number per pixel connects the two:
**when it was painted**. Graphics already has it. The painter's algorithm draws
back to front, so paint order and depth are one axis, and a depth buffer
records which stroke arrived last.

Give every element a timestamp `t` and one rule: **element i may look at
element j when `t_j <= t_i`**.

| Timestamps | What it is |
|---|---|
| all equal | a non-causal image, an encoder, one diffusion step |
| `t` = position | a causal language model |
| `t` = row, then column | [PixelRNN (van den Oord et al. 2016)](https://arxiv.org/abs/1601.06759) |
| `t` = frame number | video: free inside a frame, causal across frames |
| `t` = resolution level | [VAR (Tian et al. 2024)](https://arxiv.org/abs/2404.02905), coarse to fine |
| `t` = any shuffle | [sigma-GPT (Pannatier et al. 2024)](https://arxiv.org/abs/2404.09562) |
| `t` = stroke order | a painting |
| picture at `t = 0`, written text at `t = 1..n` | **the thought above** |

In the last row the picture's pixels share a timestamp and see each other
freely. The text's pixels carry increasing ones, see only backward, and all see
the picture. "Depending on context" becomes "depending on the timestamps".

It is not new math.
[Diffusion Forcing (Chen et al. 2024)](https://arxiv.org/abs/2407.01392) gives
every token its own noise level, which is the same move in diffusion form.

**Text stored as pixels** has its own literature.
[PIXEL (Rust et al. 2022)](https://arxiv.org/abs/2207.06991) and
[CLIPPO (Tschannen et al. 2022)](https://arxiv.org/abs/2212.08045) read rendered
text with no tokenizer.
[DeepSeek-OCR (Wei et al. 2025)](https://arxiv.org/abs/2510.18234) reports 97%
decoding precision with text tokens under 10 times the vision tokens, and about
60% at 20 times. That compares counts of tokens. A vision token is a wide
continuous vector, so the result says text tokens are a wasteful container, not
that pixels hold more.

## 7. What carries over to language

1. **Not the output head.** Next-token prediction is categorical and has many
   right answers, and no ordering of a vocabulary makes a near miss cheap. July
   argued it. October measured it: a single-peaked target recovers 28-38% of
   what a standard classifier gains over unigram.
2. **A patch is a stroke.** The byte-latent and Abstractinator runs emit one
   latent per patch and decode several bytes from it: one pass, a short
   function of position within the patch. This is a way to read what exists,
   not a proposal to build more.
3. **The timestamp mask.** Section 6, if the diffusion work resumes.
4. **Lag is already in the model.** RoPE rotates each frequency by position,
   which is a lag per frequency.

## 8. What is already here

**Praxis.**

- `HarmonicField` (`praxis/classifiers/harmonic.py`): fixed-frequency phases
  with learned amplitudes, evaluated over (position, feature).
  [harmonic_koopman.md](harmonic_koopman.md) names the phases as the fixed part
  and the amplitudes as the learned part. Evaluated over time instead of
  position, that is Section 3's rotor bank.
- `config.causal` is a bool. Section 6 makes it a tensor of timestamps, of which
  the bool is two special cases. [text_diffusion.md](text_diffusion.md)'s
  warning stands: the causality tests must keep asserting that the causal case
  is causal.
- The byte tokenizer: a pixel is three bytes, so text-as-pixels is a reshape
  away.

**Ghost Notes.** Read lightly (the opening of its `next/animation_study.md` and
two script headers), so these are pointers.

- `CartoonMotion` already writes overlapping action by hand: it throws "the
  chest before the arm and the hand last".
- Godot's `Curve3D` stores a position and two handles per point, and a cubic
  handle is the velocity there divided by three. A key with a handle is
  (direction, magnitude). Check the convention against the engine version in
  use.

## 9. Tests, cheapest first

**Test 0: the format, no network (Ghost Notes).** Store one gesture and give
each joint (amount, turn, lag). Compare by eye with what `CartoonMotion` writes
now. If three numbers a joint cannot reproduce the hand-written overlap, the
format is too small and nothing later should be built on it.

**Test 1: four heads, one trunk (CPU).** Public pen data (QuickDraw, which
sketch-rnn used), one small trunk predicting the next stroke, four output heads
trained in the same run:

1. N sampled points, one pass.
2. Points one at a time, the sketch-rnn way.
3. The same N numbers as curve coefficients, one pass.
4. The same N numbers as (direction, magnitude, lag) strokes, one pass.

Read against each other: path error, jerk, and path error when drawn at four
times the training frame rate. **What kills it:** heads 3 and 4 not beating
head 1 at equal N. Then the format buys nothing a network would not learn from
samples. FAST predicts they win, by more as the frame rate rises.

**Test 2: the harmonic head as a motion head.** Only if Test 1 passes. Head 3
with `HarmonicField`'s frozen phases as the basis, against free coefficients.

## 10. Open questions

- **Is anything here new?** Eighteen references were checked against their
  abstracts. No wider search was run. The two bold rows in Section 1 are "not
  known to this note", which is weak.
- **Pulses or rotors?** Pulses suit a reach; rotors suit a cycle. A head could
  emit both, or the choice could be per motion.
- **How many strokes?** K is a size. A fixed K with zero-magnitude strokes
  allowed is the simplest answer, and Paint Transformer's.
- **Where does a motion's training data come from?** For Ghost Notes, whatever
  its generators already write from the voices. That teaches the generators'
  habits, not better animation.
- **Does the mixture problem bite?** When motion is conditioned on a specific
  line and pose it may be nearly determined, and plain regression may do. Test
  1's data is not conditioned that tightly, so it will not answer this.

## Sources

Checked against arXiv abstract pages on 2026-12-08: every linked reference
above.

From memory, not re-checked:

- Plamondon 1995, "A kinematic theory of rapid human movements", Biological
  Cybernetics 72.
- O'Reilly & Plamondon 2009, "Development of a Sigma-Lognormal representation
  for on-line signatures", Pattern Recognition 42.
- Kuhl & Giardina 1982, "Elliptic Fourier features of a closed contour",
  Computer Graphics and Image Processing 18.
