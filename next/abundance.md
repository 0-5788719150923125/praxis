# Abundance: Figure 1 as a supply-and-demand chart, and how to break it

> Status: **written into the paper** (2026-12-12) as Section 5.3, "Scarcity and
> abundance" (`praxis/pillars/framing/abundance-frontier.md`), after the
> scaling figure; nothing built. Opened from a reading of the paper's Figure 1
> by someone just out of a microeconomics course: the U-shaped bias-variance
> panel looks like a supply-and-demand chart. More variance is needed to meet
> what the bias demands; the point where the curves meet is called efficient;
> and consensus modeling aims for exactly that point, the minimum. The objection
> that followed: "efficient" sounds as if the whole system maximizes efficiency,
> but building so that supply exactly meets demand builds for scarcity, not for
> abundance. What would a harmonic architecture look like on this chart, and how
> would one break it? The first intuition offered: minimize the structural bias
> required to learn, and let variance grow monotonically, or even
> logarithmically.
>
> Short answer: the analogy holds once three words are corrected. The minimum is
> a marginal condition, not the crossing. "Efficient" is always relative to a
> frontier, so the paper's claim is a frontier shift, not a better point. And
> the intuition, restated in the paper's own terms, is the scaling conjecture.
> The paper's Figure 1 is the scarcity chart and its scaling figure is the
> abundance chart; what was missing was the bridge, and double descent, which
> the paper never cited.
> Siblings: [forced_computation.md](forced_computation.md) (capacity paid in
> computation), [sampled_passes.md](sampled_passes.md) (abundance by repetition,
> and why it is expensive), [temperament_bias_variance.md](temperament_bias_variance.md)
> (the social reading of bias and variance, where a claim about a culture of
> scarcity would belong, not in the paper).

---

## 1. The mapping

| Economics | Figure 1 | Note |
|---|---|---|
| Demand | Complexity of the signal | What the data asks the model to express. |
| Supply | Model capacity | What the model can express. |
| Quantity ceiling below equilibrium: deadweight from trades unmade | Complexity held below the minimum: excess bias | Signal the model cannot express. |
| Quantity floor above equilibrium: deadweight from trades forced | Complexity held above the minimum: excess variance | Capacity left over, spent fitting noise. |
| Equilibrium (marginal benefit = marginal cost) | The bottom of the U | In margins the curves cross exactly here. |
| Deadweight triangle | Error above the minimum | The area between the marginal curves, from the control to the optimum. |
| Efficient frontier | The one-knob U itself | Efficiency is relative to it. |
| Technology shift | A different architecture | Moves the frontier instead of choosing on it. |
| Rival good | Local code | One unit per pattern; cost linear in patterns. |
| Non-rival good | Distributed code | Every pattern shares every component; cost logarithmic. |
| Congestion | Interference (crosstalk) | The price of sharing. |
| Information good | Fixed harmonic basis | Fixed cost once, near-zero marginal cost after. |

Supply and demand are marginal curves; Figure 1 draws totals. That mismatch is
why the U's minimum need not sit where its curves cross, and why the area
between bias² and variance in Figure 1 means nothing. Redrawn in margins (the
bias the next unit of complexity removes, the variance it adds), the two charts
are exact twins: the curves cross at the minimum, and complexity held away from
it by a ceiling or a floor loses a triangle whose area is exactly the error
above the minimum. That is the paper's Figure 8 (2026-12-12). The controls are
on quantity, not price: a price ceiling and a price floor both cut the quantity
traded, so both of their deadweight triangles sit on the same side, while a
complexity ceiling and floor push to opposite sides. (The first draft drew Figure
8 in totals with the crossing marked; an apparent "deadweight" triangle between
the crossing and the minimum came out of that drawing and disappears in
margins. Its real content is 0.033 of error, about 4%, for choosing the crossing
over the minimum: ordinary misplaced model selection.)

---

## 2. Three corrections to the first wording

**"Where they cross is efficient."** The optimum is where one more unit of
complexity removes as much bias as it adds variance. "Efficient" in economics
means no free improvement exists under the current technology. It takes the
frontier as given, so scarcity is the premise, not the finding. The objection
in the opening is exactly right about the word: efficiency does not say the
frontier is good, only that nothing on it is wasted.

**"Minimize the structural bias required to learn."** Bias cannot go to zero:
a learner with no prior generalizes to nothing (Mitchell, 1980, already cited in
the paper). A harmonic basis is in fact a strong bias, with a frozen lattice and
frozen phases. What makes it different is that it is complete: it limits which
functions are cheap, not which functions are reachable. The better phrase is
**a prior that costs little**, not a small prior.

**"Allow variance to grow monotonically, or logarithmically."** In the textbook
sense, variance is estimation noise, and nobody wants it to grow. In the
paper's sense (its "which variance" subsection), variance is the
input-conditional variation of the learned function, which is wanted as long as
it tracks the signal. The precise target: estimation cost, roughly the
parameters to fit, grows linearly in `K`, while the configurations the model
can express grow exponentially in `K`. Put the other way, covering `N` patterns
costs `log N`. That is the scaling conjecture, word for word, reached from the
other side.

---

## 3. The chart was already broken once, by abundance

Double descent (Belkin et al., 2019; Nakkiran et al., 2020): past the
interpolation threshold, where a model can fit its training set exactly, test
error falls again as capacity grows. The U is only the left half of the
picture. Neal et al. (2018) measured variance falling with width in neural
networks. Modern deep learning escapes the tradeoff by surplus: so much capacity
that the surplus stops spoiling, held in check by the optimizer's implicit
preferences.

That escape is scale, the thing the paper calls a bias. A model near a million
parameters on a large corpus sits on the left of the curve, far below the
interpolation threshold, and can never reach the second descent. So the bet is
narrower and harder than "break the chart": break it without surplus, by
structure alone. Before this note the paper drew the classical U and never
mentioned double descent, which any reviewer would have raised first.

---

## 4. Rivalry, congestion, and recombination

- **Local code = rival.** A unit dedicated to one pattern cannot serve another.
  Capacity is provisioned per pattern, for peak demand: the culture of scarcity
  in the opening, in its exact form. Cost grows linearly in patterns.
- **Distributed code = non-rival.** Every pattern uses every component. `K`
  components address exponentially many configurations.
- **The price is congestion.** Sharing produces interference in the harmful
  sense: crosstalk between patterns on the same components. This answers the
  question raised two days earlier about whether the paper means the cost of
  interference or the cost of harmony: harmony is the cheap side (composing
  patterns), and interference is the congestion price paid for it.
- **Sharing pays when demand is sparse.** Superposition appears when features
  rarely co-occur (Elhage et al., 2022). The engineering version is circuit
  switching (a line reserved per call, sized for peak) against packet switching
  (lines shared statistically, far more traffic, occasional congestion).
- **Recombination moves the bottleneck.** Weitzman (1998): when new ideas are
  made by combining old ones, the possible combinations explode, and growth is
  limited by the capacity to select among them, not by the supply of ideas. With
  `2^K` configurations available, the scarce resource is training's ability to
  find the useful ones: the conjecture's unproved half.

---

## 5. What breaking it would look like, measurably

- **A frontier plot.** Sweep one model's complexity and plot each point's bias
  against its variance: that traces the one-knob frontier. A decoupled
  architecture breaks the chart if its points land inside it, lower and to the
  left. The classical terms need retraining across seeds and data splits, so
  this is expensive, and the one-run rule (controls as in-run reads) does not
  allow a sweep inside one run. It is a separate study, if it is ever run.
- **The cheap read available now.** The code-shape probe
  (`praxis/metrics/code_probe.py`): at matched loss and width, does a harmonic
  run land on a more distributed code (higher population fraction) than a
  forward-head run? That is rival against non-rival, read directly.
- **The sparsity condition.** If sharing pays only under sparse demand, a
  harmonic run's advantage should be largest on data whose patterns rarely
  co-occur and smallest on data where they always do. A dataset split by
  co-occurrence statistics would test it.

---

## 6. The same chart, read as research allocation

Raised the same day: most trained researchers run every experiment on models of
billions of parameters and will never run one at Praxis's size. Is that a
deadweight loss, learning far less per dollar than a disciplined experiment on
one old GPU would?

In margins, the chart does fit, but with both triangles. For a given question,
an experiment's marginal value is the information it yields and its marginal
cost is compute. The efficient scale for a question is **the smallest scale at
which its answer transfers**. Running it larger is the floor side: compute spent
past the point where it buys information. Running it smaller is the ceiling
side: a cheap answer that does not hold where it matters. Both are deadweight.

What the chart does not show is which side the field is on, and the evidence
cuts both ways:

- **Labs already run small.** Scaling-law fits are made from many small models;
  µTransfer (Yang et al., 2022) tunes hyperparameters on small proxies and
  carries them up. The practice of "never small" is narrower than it looks;
  what is rare is going as small as a million parameters.
- **Small answers often fail to transfer.** Narang et al. (2021) found most
  published Transformer modifications did not help across implementations and
  scales, and some behaviors appear only at scale. That is the ceiling triangle,
  and it is the one Praxis risks.
- **The labs' objective is not only information.** Scaling laws are measured
  marginal-benefit curves: diminishing but positive returns for capability,
  which is what the money buys. Against that objective, large runs are not
  deadweight. They are an expensive point on a curve with positive slope.

So the defensible claim is narrower: for architectural questions whose answers
transfer down, the information per dollar of a tiny disciplined experiment is
far higher, and a field that rarely goes small leaves that information unbought.
Whether Praxis's answers transfer up is the open half, the same falsifier as the
paper's: if they don't, Praxis sits in the ceiling triangle. This belongs in
the note, not the paper, unless a measured transfer result backs it.

---

## 7. Open questions

- Is there an "implicit regularization" for the underparameterized regime, a
  structure that keeps surplus from spoiling where there is no surplus? The
  frozen basis is one candidate; the targeted delta regularizer is another.
- Can a run show the congestion price directly: loss on co-occurring patterns
  rising as more patterns share the same components?
- The social reading (consensus as scarcity, abundance as an architecture for a
  culture) is outside the paper on purpose. If it is ever written, it belongs
  beside temperament_bias_variance.md, with that note's caveats.

---

## Sources

- Belkin, Hsu, Ma and Mandal, Reconciling modern machine-learning practice and
  the classical bias-variance trade-off, PNAS 116(32), 2019.
- Elhage et al., Toy Models of Superposition, arXiv:2209.10652, 2022.
- Mitchell, The need for biases in learning generalizations, Rutgers
  CBM-TR-117, 1980.
- Nakkiran et al., Deep Double Descent: Where Bigger Models and More Data Hurt,
  ICLR 2020, arXiv:1912.02292.
- Narang et al., Do Transformer Modifications Transfer Across Implementations
  and Applications?, EMNLP 2021, arXiv:2102.11972.
- Neal et al., A Modern Take on the Bias-Variance Tradeoff in Neural Networks,
  arXiv:1810.08591, 2018.
- Weitzman, Recombinant Growth, Quarterly Journal of Economics 113(2), 1998.
- Yang et al., Tensor Programs V: Tuning Large Neural Networks via Zero-Shot
  Hyperparameter Transfer, arXiv:2203.03466, 2022.
