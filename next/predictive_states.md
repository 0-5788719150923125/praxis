# Predictive states: counting the patterns a model expresses

> Status: **built as a validation read** (2026-12-12): `praxis/metrics/state_probe.py`,
> logged as `val_state_count` and `val_state_dimension` (section 11). Not yet
> read on a training run. Opened from the research paper's
> two charts with an axis of "patterns to express" (`fig:scaling`, the scaling
> regimes, and `fig:paths`, the observers converging in time). Nothing in
> Praxis measures patterns, so both axes are schematic. Counting Markov chains
> or n-grams by length was considered and rejected. The set of n-grams is fixed
> by the text, not the model, so two models read the same count. And with
> corpora this large, every short n-gram is reachable by any model: the
> question is never whether a model *can* express a pattern but how *likely* it
> is to, and that likelihood falls with length. A pattern count has to come
> from the model's own predictions and has to count only what the model
> predicts with real probability.
>
> Short answer: count the model's **predictive states**. Read the next-byte
> distributions a model produces on a fixed held-out sample, and count how many
> of them are distinguishable at a stated resolution, keeping only the states
> that predict their own contexts better than the consensus does. The count
> over a sweep of resolutions gives a slope, an effective dimension, that is
> the measured counterpart of the conjecture's `K`. It runs inside validation
> beside the code-shape probe and needs no generated corpus.
> Siblings: [abundance.md](abundance.md) (the frontier figure),
> [unearned_capacity.md](unearned_capacity.md),
> [information_density.md](information_density.md); the code-shape probe in
> `praxis/metrics/code_probe.py`.

---

## 1. Where this lands

| Piece | Today | With this |
|---|---|---|
| `fig:scaling` x-axis, "Patterns to express (N)" | schematic | `N` read per run, at a stated resolution |
| `fig:paths` y-axis, "Patterns" | schematic | the same read over training steps |
| Scaling-slope conjecture (`conjectures/scaling-slope.md`) | counting half proved, slope unmeasured | a measured `N` and dimension to set against resources |
| Code-shape probe (`val_code_*`) | local vs distributed in the units | a sibling read in the outputs |

---

## 2. Which patterns can show the log regime at all

This sets what the count must measure, so it comes first.

If the `N` patterns are independent of each other, random facts for instance,
then merely naming which `N` a model holds takes about `N` times the bits per
pattern. That is an information bound, and no basis escapes it, harmonic or
otherwise. The measured capacity of language models agrees: about 2 bits per
parameter (Allen-Zhu and Li, 2024) to about 3.6 (Morris et al., 2025), so
storing independent patterns costs resources linear in `N`. The proved counting
half of the conjecture (`K` components address exponentially many
configurations) is about how many patterns a code can *address*, not how
cheaply a model can *choose* an arbitrary `N` of them.

The logarithmic regime can therefore appear only on patterns that share
structure: `k` factors with `m` values each make `m^k` combinations from `k*m`
pieces. A model that learns the pieces expresses combinations it never saw. So
the count must include patterns the model was never shown, and must come from
held-out text, not the training set.

---

## 3. The idea, stated exactly

On a fixed held-out sample of `n` positions (same seed and documents every
validation, so a run is read against itself):

1. **Predictions.** At each position `i`, the model's next-byte distribution
   `p_i` (256 values, cheap at byte level).
2. **Distinguishable.** Two predictions are distinct when their Hellinger
   distance `sqrt(1 - sum sqrt(p q))` exceeds `eps`. It is a bounded metric,
   so a greedy `eps`-net is well defined, and the whole pairwise matrix is one
   matmul of square-root probabilities. (Jensen-Shannon was the first choice;
   it has no matmul form.)
3. **Covering.** Build the net greedily: walk the positions, open a new center
   whenever a prediction is farther than `eps` from every center, and assign
   each position to its nearest center. The number of centers `N_eps` is the
   covering number of the model's predictions at that resolution.
4. **Only states that beat the consensus count.** For each center, compare the
   mean log-loss of its members on their actual next bytes under the center's
   prediction against the same members under the sample's marginal (the
   consensus prediction, the average of all `p_i`). A center counts only when
   it wins. A state that merely restates the average is not a pattern.
5. **Report two numbers:**
   - `val_state_count`: `N_eps` at a reference `eps`, counting only winning states.
   - `val_state_dimension`: the slope of `log N_eps` against `log(1/eps)` over
     a fixed ladder of `eps` (box-counting dimension). This removes the choice
     of `eps` as a tuned number, and it is the quantity the conjecture speaks
     to: a code with `K` effective components has a covering number growing
     like `(1/eps)^K`, so the slope reads `K` off the outputs.

The read is on likelihood, not possibility: a pattern the model gives little
probability never forms a separate state, because its prediction stays near
the consensus.

---

## 4. Why two models differ on it

- A consensus model merges contexts. Where the corpus has several patterns
  that a cheap model cannot separate, it predicts their average, and the
  states collapse into one center that loses to (or ties) the marginal.
- A model that composes patterns separates contexts it has never seen in
  combination, so its covering number grows with the structure it has learned,
  not with what it memorized.
- The count is monotone in resolution and bounded by `n`, so it compares runs
  only at the same `n` and the same `eps` ladder.

---

## 5. The softmax bottleneck, and what this read can and cannot say about the head

A linear head maps a `d`-dimensional hidden state to logits, so the matrix of
log-probabilities over all contexts has rank at most `d + 1` (Yang et al.,
2018). The harmonic head does not lift that cap: it scores `h * (1 + b)` with
the same linear scorer, and `h * (1 + b)` is still a `d`-dimensional vector.
A rank read would show the two heads equal by construction.

The covering number is not capped by rank. Points in a `d`-dimensional space
can be covered by up to about `(1/eps)^d` balls, exponentially many in `d`, so
two heads of equal rank can still differ in how many distinguishable states
they actually populate. That is the comparison worth having, and it is why the
dimension (section 3, step 5) is reported next to the count.

---

## 6. Prior art, closest first

- **Causal states and statistical complexity** (Crutchfield and Young, 1989;
  Shalizi and Crutchfield, 2001). Two histories belong to one causal state when
  they predict the same future. This read is the model-side version: the
  states are the model's own predictions, merged at a finite resolution.
- **Softmax bottleneck** (Yang et al., 2018). The rank cap of section 5.
- **Covering numbers and box-counting dimension.** The standard measure of how
  many distinguishable points a set holds at a given scale.
- **Species-richness estimation** (Chao, 1984). A finite sample undercounts
  rare classes. Chao1 estimates the unseen ones from the counts of states seen
  once and twice; it applies to the centers directly (section 8).
- **Capacity in bits per parameter** (Allen-Zhu and Li, 2024; Morris et al.,
  2025). The linear baseline of section 2.

---

## 7. What is already here

- `praxis/trainers/backpropagation.py`, the validation step: the code-shape
  probe, the source and history swap costs all run on the validation batch's
  forward. The predictions this read needs are already computed there.
- `praxis/metrics/code_probe.py`: the house pattern for a validation probe
  (strided to `MAX_ROWS`, finite-sample corrections, fractions that compare
  across widths) and the chart registration in
  `praxis/metrics/training_metrics.py`.
- Byte-level vocabularies (256) keep the distributions small.

---

## 8. Tests, cheapest first

1. **Known source.** A unit test with a hand-built Markov source of `S` states
   standing in for a model's predictions. The count should recover `S` at small
   `eps` and merge states as `eps` grows past their separation. No training and
   no corpus.
2. **Within a run.** Add the read to validation and watch it on beta and a
   local run: does `N` grow during training, does it track loss, and does the
   dimension settle?
3. **Sample sufficiency.** Count at `n/2` and at `n`, and compare Chao1 with
   the raw count. If the count still climbs linearly at `n`, it is sample-
   limited and must be read as a lower bound.
4. **Heads at equal rank.** The same body with the linear head and the
   harmonic head: equal rank by construction (section 5), so any difference in
   count or dimension is the field's.
5. **Against resources.** `N` over training steps against compute spent, read
   within each run, is the time-domain chart (`fig:paths`). The resource-domain
   chart (`fig:scaling`) needs runs that differ only in size, which no existing
   pair of runs does.

---

## 9. Open questions

- **The reference `eps`.** The dimension avoids it, but `val_state_count`
  needs one. A candidate with no tuning: the JS divergence at which two
  distributions become separable in the number of samples one state's members
  supply, so the resolution follows the sample.
- **Position mixing.** Early positions in a context predict near the marginal
  for every model. Should the read skip a warm-up prefix, or weight positions
  by context length?
- **What counts as composition.** The count shows that states are separated,
  not that they were built from shared pieces. A model that memorized many
  contexts also separates them. Held-out text guards against pure
  memorization, but a sharper read would test states on combinations absent
  from training, which is the generated-corpus experiment below.

---

## 10. The alternative held in reserve: planted patterns

The direct test of the conjecture plants the patterns: generate text from `k`
factors with `m` values each, train on a fraction of the `m^k` combinations,
and count the held-out combinations the model produces correctly above a fixed
confidence. Sweeping `k` and `m` against resources draws `fig:scaling` with a
known `N`. It controls `N` exactly and measures composition directly, but it
needs a generated corpus and training runs of its own. The predictive-state
read comes first because it runs on every existing run for free. The planted
version is the falsifier to build if that read suggests the slope differs.

---

## Sources

- Allen-Zhu, Z. and Li, Y. (2024). Physics of Language Models: Part 3.3,
  Knowledge Capacity Scaling Laws. arXiv:2404.05405.
- Chao, A. (1984). Nonparametric estimation of the number of classes in a
  population. Scandinavian Journal of Statistics 11(4), 265-270.
- Crutchfield, J. P. and Young, K. (1989). Inferring statistical complexity.
  Physical Review Letters 63(2), 105-108.
- Morris, J. X. et al. (2025). How much do language models memorize?
  arXiv:2505.24142.
- Shalizi, C. R. and Crutchfield, J. P. (2001). Computational mechanics:
  pattern and prediction, structure and simplicity. Journal of Statistical
  Physics 104, 817-879.
- Yang, Z., Dai, Z., Salakhutdinov, R. and Cohen, W. W. (2018). Breaking the
  softmax bottleneck: a high-rank RNN language model. ICLR 2018.

---

## 11. As built, and the first reads

`praxis/metrics/state_probe.py`, called from the validation step on the
batch's own logits (no extra forward), on the copy probe's first 64 rows.

- `ROWS = 2048` positions, evenly spaced over the batch's scored positions; a
  batch with fewer is skipped, so values always compare at the same sample.
- `EPS_LADDER = 0.5 ... 0.0625`, a factor of `sqrt(2)` apart, Hellinger.
  `REFERENCE_EPS = 0.25` for the count.
- The dimension uses rungs below half of `ROWS` and needs at least three:
  with two, an untrained model's near-identical predictions, which all split
  at one fine scale, read as a slope of about 9.
- Vocabularies above 4096 are skipped (the square-root matrix is
  `ROWS x vocab`).

First reads, before any run (2026-12-12):

| Model | Loss | Count | Dimension | States per rung, coarse to fine |
|---|---|---|---|---|
| omega `3bbe7f0c6`, trained, on next/ prose | 1.58 | 0.24 | 2.15 | 93, 281, 541, 894, 1253, 1535, 1718 |
| the same model, fresh init | 5.58 | 0.0005 | none | 1, 1, 1, 3, 1068, 1452, 1560 |
| synthetic families of k free directions | | | k=1: 1.0, k=2: 1.8, k=3: 2.3, k=5: 3.4 | |

The count is a fixed-sample read: on the trained model it is 0.33, 0.25 and
0.18 of 1024, 2048 and 4096 positions, so the number of states keeps growing
with the sample and the count never estimates the total (Chao1 would be the
next step). The dimension holds at 2.1 to 2.3 across those samples. It
underreads high dimensions: the synthetic family with 5 directions reads 3.4,
and with 8 it saturates and reads nothing, so values above about 3 are lower
bounds at this sample size. Cost is about 0.5 s per probe batch on a desktop
CPU.
