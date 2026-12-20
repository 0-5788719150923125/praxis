# A cache of support vectors, kept with their text

> Status: **built as `--fast-weights hinge_cached`, and with the exchange of Section 5 as
> `hinge_exchange`** (2026-12-18). Omega runs both next under `hinge_effort`, where the
> vectors also [price the solve](priced_effort.md). `hinge_cached` ran for 152
> steps (8fa845a5e): too short to judge, but every set's price had fallen to 0.
> Opened from the paper's own claim (`praxis/pillars/threads/acceptance.md`, the chat
> section): the memory a conversation builds is a cache of its support vectors. In the
> code that cache was emptied at the end of every document. The proposal: keep a small
> one offline, as variable-length sets of the enclave's values, so that the model has
> to learn what they mean in continuous space, while the text stays with them as both
> the witness and the artifact.
>
> Short answer: built. One set per document, up to 32 vectors, 64 sets. Each vector
> has to spell the text that made it, and each set is kept for as long as losing it
> would cost something.
>
> Siblings: [chirp_windows.md](chirp_windows.md) (the enclave the vectors come from),
> [hinge_fast_weights.md](hinge_fast_weights.md),
> [operators.md](operators.md) (runs beside this one),
> [priced_effort.md](priced_effort.md) (what else a stored vector can know),
> [ghosts_at_the_door.md](ghosts_at_the_door.md) (whether an answer fits who asked).

---

## 1. What a set is

After each trained forward one document is drawn, and the positions it surprised the
enclave at (verdict more than 1.5 standard deviations above its forecast) are stored
together. A member holds four things: the state the prediction was made from, the
correction, the verdict and the surprise. A document with three hard places leaves
three vectors, one with thirty leaves thirty.

Education research has a definition of context that fits closely, and it shaped the
build: a constellation of conditions that endure, that can be met, represented and
passed on, and that matter for what is being learned.

| In that definition | Here |
|---|---|
| A constellation | A set, read as a set: every member's meaning includes the mean of the others |
| Enduring | It outlives its document |
| Met, represented, passed on | Text, the vectors made from it, and text spelled back |
| Matters for the learning | Its price, Section 3 |

(Source held back until its author has been asked.)

A document's own corrections, which the hinge already stores, are learning in context.
A set from another document is learning with context.

## 2. The text as witness and artifact

Stored vectors go stale. They were made by an older version of the model, and nothing
about a vector says whether it still means what it did. Text does not go stale, so
each member keeps the 16 tokens that end with the input it missed.

- **Artifact.** The text made the vector.
- **Witness.** The text grades what the model takes the vector to mean. One learned map
  turns a member and its set into a vector, and that vector has to spell the 16 tokens.

What later documents read is that same vector, so the meaning they get is one the text
has checked. The spelling loss reaches only the map and the speller. It cannot reach
the enclave or the trunk, and it is left out of the reported loss.

## 3. What a set is worth

In a support vector machine an example's multiplier is its price: zero means it can be
removed and nothing moves. The cache computes the same quantity. In the backward pass,

    price_k = - sum_t w_{t,k} dL/dw_{t,k}

is, to first order, the loss gained by losing set `k`, where `w_{t,k}` is how much
position `t` read it. The cheapest set leaves when a new one enters. Newcomers enter at
the mean price, so they stay long enough to be priced. The paper notes that a cache of
support vectors keeps noise, because noise is always inside the margin. The price is the
answer to that: noise enters, helps nobody, and leaves.

Documents are drawn at random instead of hardest first, for the same reason.

## 4. What to read

| Reading | What it says |
|---|---|
| Text spelled back | Whether the vectors mean anything: all sets, the newest one (never trained on), and the commonest token guessed everywhere. |
| Cost of closing it | Bits lost without the cache, on validation text. The main number. |
| Cost of the wrong set | Bits lost when the chosen set is swapped for another. Near 0 while closing costs something = any set will do, so it works as a bias. |
| Age of the sets | Greatest age growing past the number of sets = some endure. |
| What a set is worth, sets earning their place | Prices, and how much weight positions put on the cache at all. |
| Length of a set | Near 2 or 32 = the threshold is wrong. |

A short check on the real model (2026-12-18, 138 steps, half the batch arithmetic): the
newest set's text was spelled 24% right against 17% for the commonest byte, sets held 17
vectors on average, the oldest had outlived 104 admissions, and steps cost no more than
before. Closing the cache changed validation by less than 0.01 bits in either direction,
which is too early to read.

**What would end it.** Vectors that spell their text while the cost of closing the cache
stays at zero: the model understands what is in the cache and has no use for it. If
they stop spelling it, the vectors are going stale faster than the map can follow, and
the set should be remade from its text (Section 7).

## 5. The exchange

Proposed after the first run: the stored vectors should be judged by a learned function
themselves, in reverse. Witness and backbone do the same thing, a vector in and a vector
out, at a fixed timing, so it stops mattering which one starts. That is what forces the
stored region to learn.

Built as one shared function `f` and two sides:

    inner <- f(outer) + what the sets hold near outer
    outer <- f(inner) + the state that opened

**Who starts.** Updated together, the two lines are two separate conversations that never
touch. One begins with the backbone: its state, the cache's reply, the backbone's answer.
The other begins with the cache. If a hop changes nothing, the two have arrived at the same
place, so the size of the last move measures how much it still matters who spoke first.

**What forces learning.** The function trains on the cache alone, without the backbone.
Every stored vector opens with its state and must hear its correction, then opens with its
correction and must hear its state. Its own set is closed, so the other 63 have to hold
enough to answer for it. The gap between the two conversations is in the same loss.

**Length.** At most 8 hops, and a position stops when its last move is under 1%. The first
hop looks at the nearest sets. Each later hop divides the sharpness by its number, so the
search starts cheap and narrow and widens.

**A fault the pattern count found.** A count of distinct patterns (the Vendi score) showed
195 among the stored corrections, 10 among the meanings the map gave them, and 1.7 among
whole sets. Averaging a set's members left what every set shares, so any set did as well as
any other. Meanings are now measured from the mean of the cache. In the same short check that
gave 74 meanings and 23 sets, and the cost of being handed the wrong set went from 0 to 0.12
bits. Closing the cache still did not cost anything after 100 steps.

| Reading | What it says |
|---|---|
| Patterns held (K) | Distinct patterns stored, told apart, and across sets. Sets near 1 = collapsed. |
| Does it matter who spoke first | The gap after the first hop and the last. |
| Hops to settle, positions settled | The length of the conversation. |
| Sets in view | How wide the first and last hops look. |
| Stored vectors answered by the others | Cosine above chance, in both directions. |
| Cost of silence | Bits lost when positions read without conversing. |
| Age, price and share ejected early | What leaves, and when. |

## 6. The world

The Dynamics tab draws the cache as a planet seen from inside, with the enclave burning at
the center (`praxis/web/src/js/world.js`). Place is meaning: sets sit where the top three
principal axes put them. Land is where vectors are stored, and open sea is what the cache
holds nothing about. Height is price, color is the kind of text, a glow and a ray from the
core show how much the last batch read a set, and craters are ejected sets. Three axes of 256
are a shadow of the real arrangement, so two sets that look close may not be.

The dashboard can be published, so its data carries shares of letters, digits and spaces
and no text.

## 7. Not built

- **Remaking a set from its text.** The text is stored, so a set could be run through
  the current model again. It costs a forward over 16 tokens per member, and more of
  the document would have to be kept.
- **Training on the cache.** The text of a dear set is an example worth seeing again.
  That turns the cache into a teacher.
- **One set made from many.** Documents that surprise the enclave in the same way could
  share a set. Measured in [cluster_weights.md](cluster_weights.md): at the same storage,
  groups across documents say far more about the next correction than stored examples.
- **Shipping it.** The cache is saved with the model, text included. A published model
  would publish that text, so private data must not be trained on with this profile.
