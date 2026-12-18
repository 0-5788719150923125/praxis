# Support vectors that price the thinking, in loops and in reach

> Status: **built as `--fast-weights hinge_effort`, which omega runs next** (2026-12-18).
> Checked for about a minute on omega's real configuration, never trained in earnest.
> Opened from the [cache of support vectors](support_vector_cache.md) and from the
> deliberate budget of the solve: omega runs up to 32 loops at every position whether or
> not they help. The proposal: let a stored vector also say how much thinking paid off
> where it came from, and let that buy loops for positions that resemble it. A dial like
> `/effort` sets how much may be bought, and each purchase leaves a vector behind for the
> next loops to read. Then the same for attention: take away the free view of the whole
> prefix, and let a position buy how far back it reads out of the same budget.
>
> Short answer: built whole, on both axes. The receipts are exact. Whether they forecast
> anything the position's own state does not already say is the open question, and so is
> whether bought reads win back what the window gives up. The run measures both.
>
> Siblings: [support_vector_cache.md](support_vector_cache.md),
> [chirp_windows.md](chirp_windows.md) (Section 8: what stopping early costs),
> [error_floor.md](error_floor.md).

---

## 1. The parts

| Part | What it is |
|---|---|
| **Receipt** | What each block of loops bought at a stored vector, in bits |
| **Bid** | What a position expects of the loops ahead, from the receipts of the vectors nearest to it |
| **Price** | The bid that has to be beaten: whatever makes the bids spend the budget exactly |
| **Effort** | The budget. low 1/8, medium 1/4, high 1/2, max all of the loops |
| **Track record** | A vector whose receipts matched what its consulters went on to gain counts for more |
| **Thought** | One new support vector per purchase, read by the position's later loops |

Two loops are free. After loops 2, 4, 8 and 16 the next block, as long as everything so
far, is for sale. A position that does not buy holds its state, and the others can still
read it. When nobody is buying, one last loop is run by everyone together. It gives the
answer and carries the gradient.

Training cycles through max, high, max, medium, max, low, so one model can be run at any
level. Receipts come from the max solves only, because only there is it known what the
later loops were worth. One document of one row is graded each time.

## 2. The second axis: reach

With the whole prefix in view from the first loop, nearly all of the gain sat in loops 3
and 4 (Section 5). There was little for the later loops to do. With a window, information
moves one window per loop, so a position can get a distant fact in two ways: wait for it
to arrive, or pay to go and read it. That makes depth worth something, and it makes the
choice between the two a real one.

`--attention-type infini_reach` gives every position its own segment of 32 and the one
before it. The rest is a ladder:

| Rung | What it adds | Multiplications, 8 heads of 32 |
|---|---|---|
| 1 | The compressed memory of everything older | about 8,000 |
| 2 to 5 | 1, 2, 4 and 8 of the older segments, word for word | 16,000 per segment, and 8,000 to ask again |

- **The fuzzy cache is the index of the exact one.** Segments are read in the order of the
  weight the compressed memory gives them.
- **One softmax.** Window, segments and memory are parts of a single ghostmax, each
  entering by its log-sum-exp. The memory stands only for what was not read. A position
  that buys everything gets full attention exactly (checked, to 1e-7), so nothing is lost
  that cannot be bought back.
- **Passes.** Every rung asks again with what the one below it found. This is recurrent
  depth inside attention, and it starts at zero.
- **Held.** A purchase is read once and stays in the softmax until the next one, so the
  solve still has something fixed to settle against.

**Receipts for a rung.** At one sale of each full solve, taking turns, the next loop is run
with 0, 1, .. 5 rungs, all else equal. The differences in bits are what each rung bought.
Half of these trials start from an empty shelf and half from a full one, and the two are
kept in separate books, since replacing what is held is worth less than a first look.

**One market.** Bids for loops and for rungs are sorted together, each per multiplication,
and one price clears them. Nothing says how the budget should be split.

**The enclave has a say.** Its grade forecast, the surprise one position back and the
agreement of its heads are part of every mark, so a stored vector can tie its receipts to
how sure the enclave was.

**The interface is general** (`praxis/ladders.py`): a module names its ladder, says what
each rung costs at each position, and does the work when it is ordered. The market finds
it, keeps receipts for it and sells it at the common price. Ladders take turns being
tried, one per full solve, so a step costs the same however many there are, and each kind
of work gets its receipts less often. A module can also ask what the stored vectors
answered each position at the sale (`advice`) and let that steer what it looks for.

The second thing sold this way is a memory of order, read coarse to fine
([folded_eight.md](folded_eight.md)). Candidates, none of them built: operator chains
longer than three steps, more hops of the exchange with the cache, more experts per token,
wider feedforward layers.

## 3. Why a price and not a threshold

A threshold on confidence has to be tuned and means something different in every model.
Here only the budget is set. The price is found by sorting the bids and reading off the
one at which the budget runs out, so it has no step size and no setting. It is the
multiplier of the budget, the shadow price of the paper. When the bids run out before the
budget does, the price is 0 and the rest is left unspent: the model may decline to think.

The bid is the best average over the blocks ahead, so a position can pay for a useless
block to reach a useful one behind it.

## 4. What keeps it honest

- The forecast's loss stops at the forecast. The trunk cannot earn loops by inflating a
  bid.
- The choice to stop has no gradient, so there is no pressure toward always stopping or
  never stopping. Learned halting is known to collapse in both directions.
- Forecasts are scored on a document before its receipts are stored.
- A linear map forecasts the same gains from the state alone. This is the control that
  matters. If the cache does no better, the support vectors are not what knows.
- The same loops handed out blindly are the other control, in training (`Bits Bought`)
  and on validation text (`Cost of Misplaced Loops`).

## 5. What the first minute showed

Omega's configuration, FineWeb rows, about 40 to 110 steps, one seed. This says the parts
run. It does not say they help.

| | |
|---|---|
| Receipts against the model's own loss, one row of 2048 bytes | 9800.79 bits both ways |
| Step time against `hinge_exchange` | about 0.54 s against 0.42 s |
| Where the bits were bought | nearly all in loops 3 and 4: 0.44 to 0.57 bits per patch. Later blocks between -0.05 and +0.02 |
| Loops spent at low, medium, high | 4.6 to 5, 5.4 to 7.5, 5.4 to 10, of budgets 4, 8, 16 |
| Variance forecast, cache against state alone | 0.5 to 1.5% against -9 to 0% |
| Low effort against the full solve | +0.0002 to +0.009 bits per byte |

An early model has little use for depth, so there is little to sell. The figures in
[chirp_windows.md](chirp_windows.md) come from a finished run, where stopping after 8
loops cost 0.010 bits per byte and after 16 cost 0.0014. That is the size of the prize:
on ordinary text the late loops are nearly free to drop, and the interesting case is the
few positions where they are not.

The table above is from before the second axis. With `infini_reach`, 66 steps:

| | |
|---|---|
| Receipts against the model's own loss, one row | 9699.0 bits both ways |
| Step time, peak memory | about 0.65 s, 3.7 GB (1.65 GB with full attention) |
| What a first rung buys, the compressed memory | 0.0006 to 0.005 bits per patch |
| What exact segments add to it | 0.0001 to 0.0006 each |
| Rungs climbed at low, medium, high | 0.8, 0.9, 1.6 of 5 |
| Cost of reading nothing older | -0.001 bits per byte: no use yet |
| The memory points to the segment attention would weigh most | 25%, chance is 21% |

At this age the model predicts from the last few patches, so there is nothing far away it
knows how to use. This says nothing about a trained one.

The number of loops a full solve takes jumped from about 8 to over 20 in these checks.
`hinge_exchange` did the same at the same step, so the jump comes with the cache and not
with the purchases.

## 6. What would end it

- **The state knows as much.** `Do the Receipts Forecast`: the cache's line at or below
  the line of the state alone, once both are above 0.
- **It does not matter who thinks.** `Cost of Misplaced Loops` at 0 while low effort costs
  something.
- **The window is never won back.** `Cost of Reading Nothing Older` at 0 means the far
  past is not used at all. A run that ends well behind beta at equal bytes means the
  purchases do not pay for the missing free view.
- **The index does not work.** `Does the Fuzzy Cache Find the Page` at the level of chance.
  Then the exact rungs read arbitrary segments, and recency would be a better order.
- **There is nothing to sell.** `What a Block of Loops Buys` at 0 for every block past the
  second. Then the depth is the waste, and 4 to 8 loops would do for everyone.

## 7. What it does not save yet

A training solve runs every position together, so a stopped position saves nothing until
all have stopped. Generation is different. Only the tip has to answer, so the solve ends
when the last two positions stop buying. The dial works there today: `effort=low` in the
generation settings. Dropping stopped positions from the batch is the next step if the
forecasts turn out to be worth something.

## 8. Nearby work

Found by a short search and read in summary only.

- Pricing inference by a common shadow price per query: *The Shadow Price of Reasoning*
  (arXiv:2606.03092), and before it *Learning How Hard to Think* (arXiv:2410.04707),
  which trains a predictor of marginal benefit.
- Choosing where to stop from the exits of the nearest stored examples: *RAEE*
  (arXiv:2405.15198).
- Looped models with learned halting, and how it fails: *Adaptive Depth in Looped
  Transformers* (arXiv:2607.20519), *Do Halting Heads Really Save Compute in Looped
  Language Models?* (arXiv:2610.32246). The second is a warning for this note: count the
  loops that were really run.
- Compressed memory beside local attention, one segment at a time: *Infini-attention*
  (arXiv:2404.07143), which adds the two through a learned gate.

So a price on compute and a memory of exits are both known. What was not found is the two
together inside one solve: priced per position and per block, by vectors the model keeps
for another reason, with a thought written at each purchase.
