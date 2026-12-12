# Error floor: flooding at a level the run sets for itself

> Status: **idea, nothing built** (2026-12-12). Opened from the supply-and-demand
> reading of the paper's Figure 8 ([abundance.md](abundance.md)): if a market
> can have a ceiling or a floor, why not put one on error? Racing past a certain
> point toward the absolute minimum of training error seemed like a problem in
> itself, so why not enforce "error may not go below X" or "error must never go
> above Y"? Both are valid strategies with names: a floor on training error is
> flooding (Ishida et al., 2020), and a ceiling is a constrained objective
> enforced by a Lagrange multiplier (GECO, Rezende and Viola, 2018). The paper
> now says so in Section 5.3, as guards on the U rather than price controls.
> This note is the build question: Praxis has neither as a loss, and flooding's
> level is a hyperparameter, which this repo avoids.
>
> Short answer: a floor tied to the run's own held-out loss needs no tuning, but
> it only does anything where training loss falls below held-out loss, that is,
> where data repeats. Most Praxis runs stream fresh data, so the first step is to
> measure the gap, not to build the floor.
> Siblings: [abundance.md](abundance.md) (the figure and the reading),
> [unearned_capacity.md](unearned_capacity.md).

---

## 1. Floors and ceilings on error, and why they are guards

| Control | What it does | Side of the U it guards |
|---|---|---|
| Floor (flooding) | Below a level `b`, the gradient is reversed, so training loss hovers at `b`. | Variance: blocks the race to zero training error, which is memorization. |
| Ceiling (constraint) | A Lagrange multiplier rises while error exceeds `Y` and falls once it is met. | Bias: blocks a model settling short of fitting. |

A price control fixes the price and lets quantity fall where it may, so it
always destroys surplus (Figure 8's triangles). An error floor or ceiling fixes
the outcome and lets training find the complexity that reaches it. Set at the
right level it guards the minimum; set at the wrong level it loses exactly the
triangles in the figure. Everything therefore rests on the level.

The flooding objective, in full:

```
L_flood = |L - b| + b
```

Above `b` this is the ordinary loss. Below `b` its gradient points the other
way, so the parameters climb back toward `b`, and training random-walks along
the level set `L = b`. Ishida et al. report flatter minima and better test loss
in multi-epoch training, with `b` chosen on a validation set.

---

## 2. The level, without a hyperparameter

`b` per run is a tuned constant, which this repo does not allow. Candidates for
a level the run sets itself, best first:

1. **The run's own held-out loss.** `b_t` = an EMA of the latest validation
   loss. The floor then reads: training loss may not fall below what the model
   achieves on data it has not seen. The generalization gap is held near zero
   by construction, and the floor moves down as the model improves. The cost:
   validation now feeds training. That leak is small (one scalar per
   validation pass), but held-out loss stops being a fully clean read once the
   floor binds, and that has to be said wherever it is reported.
2. **Per position, the model's own earlier loss on the same token** (in the
   spirit of per-sample flooding, iFlood): repeated text may not be learned
   below the loss it had on first sight minus a margin. That needs a margin,
   which is a hyperparameter again.
3. **A measured noise floor** of the data, for example from a compression
   bound. Hard to estimate for text, and too loose to bind.

Option 1 is the one worth building. The same shape as the harmonic head's
smoothness prior, whose target comes from the run instead of a flag.

A ceiling has the mirror form and already exists in spirit: the harmonic head's
smoothness strength and the dissonance objective are both Lagrange multipliers
driven by dual ascent toward a target. A ceiling on the main loss itself would
only matter for auxiliary objectives that compete with it; for the main loss,
"must not exceed Y" is what ordinary training already does.

---

## 3. Where it can matter in Praxis

Flooding binds only where training loss goes below held-out loss, which means
data the model sees more than once. A streamed corpus seen once has almost no
gap, and the floor would never trigger.

- **Likely to bind:** small or repeated sources (the focused and knowledge-base
  datasets, odtrta's living dataset, vision captions if small), long runs on
  small mixtures, and fine-tuning.
- **Unlikely:** streamed FineWeb-scale pretraining.

So the first step is a read, not a loss: **the generalization gap**, an EMA of
training loss minus validation loss, logged per run. Praxis does not log it as
a metric today. If it stays near zero for a run, flooding has nothing to do
there. If it opens, the floor has a measured place to act, and the gap itself
gives the level.

---

## 4. If it goes ahead

- **Shape:** a loss wrapper profile around the main objective (behavior is a
  profile, not a flag), with `b` from option 1 and the floor off until the
  first validation pass.
- **Reads:** the gap (before and after), how often the floor binds (fraction
  of steps with `L < b`), and held-out loss against a run without it. The
  one-run rule applies: the floor's effect has to show as an in-run read, for
  example the gap closing once it starts binding, not as a second arm.
- **Test, cheapest first:** a small repeated dataset where the gap opens
  quickly; watch whether held-out loss stops rising once training loss is held
  at it.

---

## 5. Open questions

- Does holding the gap at zero slow learning on data that will repeat later?
  Flooding trades fitting speed for flatness.
- With recurrent depth or an equilibrium solve, does a reversed gradient
  destabilize the solve? The contraction read would show it.
- Is per-token flooding better than a batch-level floor for text, where some
  tokens are deterministic (their loss should reach zero) and others are not?
  A uniform floor would push the deterministic ones away from zero, which is
  wrong. This may be the strongest argument for a per-token level.

---

## Sources

From memory, not searched:

- Ishida, Yamane, Sakai, Niu and Sugiyama, Do We Need Zero Training Loss After
  Achieving Zero Training Error?, ICML 2020, arXiv:2002.08709.
- Rezende and Viola, Taming VAEs, arXiv:1810.00597, 2018.
- Xie et al., iFlood: A Stable and Effective Regularizer, ICLR 2022.
