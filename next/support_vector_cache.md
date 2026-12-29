# A cache of support vectors, kept with their text

> Status: **built as `--fast-weights hinge_cached`, and with the exchange of Section 5 as
> `hinge_exchange`** (2026-12-18). Omega runs both next under `hinge_effort`, where the
> vectors also [price the solve](priced_effort.md). `hinge_cached` ran for 152
> steps (8fa845a5e): too short to judge, but every set's price had fallen to 0.
> Omega ran `hinge_novel` (2026-12-23, Section 8): a member stays only while the
> rest of the cache cannot stand in for it. It now runs `hinge_absorbed` (2026-12-27,
> Section 9): a member also leaves once the model reads its text as well as ordinary
> text.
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
the set should be remade from its text: run through the current model again, which
is not built.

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

## 7. Keeping what still surprises (`hinge_regraded`)

Added 2026-12-22. The paper's first paragraph: a classifier trained on the hinge is fixed
by the examples inside the margin, and "every other example can be deleted without
moving the boundary."

**What the price did.** In the first long run (bd029efdc) the sets' prices stayed near
3 x 10^-7. Those that left scored about the same as those that stayed, and 61% of them
left before the cache had turned over once. As a rule for leaving, the price was close
to random.

**Two rules that should agree.** A set whose constraint does not bind has a price of 0,
so in theory "price above 0" and "still inside the margin" pick the same sets. The
price is estimated from the loss; the margin can be measured.

**The change.** Each member also keeps its state as it was, the input that came next and
16 of the inputs it had seen. At each admission the enclave as it is now grades every
member again (`Enclave.regrade`), and the set whose members surprise it least on average
leaves. A set the model has learned is no longer a support vector. Surprise is the
verdict above its forecast, so text that is hard because it is noise stops surprising
once the forecast expects the miss.

**Admission had to change too.** The cache admitted by the surprise of the line the
document had bent. On omega's config only 27% of the positions admitted that way were
surprising on the straight line, and the regrade, with no document, agrees with the
straight line (correlation 0.97). The first try ejected newcomers at about 17
admissions old. A regraded cache now admits by the straight line's surprise: the part
that outlives the document.

**Short check** (200 steps): newcomers regraded at 1.8 standard deviations, held sets at
1.3, leaving sets at 0.3, leaving at about 55 admissions old. The leaving set's price
stood at the 66th percentile: the two rules choose differently.

**What would say it was wrong.** Greatest age rising without end: noise holding its
place.

## 8. Keeping what only it holds (`hinge_novel`)

Added 2026-12-23.

**Why the regrade failed** (run 819ba49f8, 3,928 steps). A member's state was saved once,
at admission, and graded by the enclave as it is now. The model drifts, so an old state
sits off today's line because it is old. In the last checkpoint, held surprise rose
with age (rank correlation 0.50), 97% of ejections were sets younger than one turnover,
and the oldest set had outlived about 8,000 admissions. The rule kept what was stale.

**The rule.** Compare the stored corrections only with each other. Fit each member's
correction from all the others by ridge regression (the enclave's ridge, 1% of the mean
eigenvalue). Its leverage is the share of its own fit that comes from itself: 1 =
nothing else in the cache can say it, 0 = the others say it all. Every member under 0.5
leaves, the least novel first, and each departure is a rank-one update of the inverse,
so the others' leverages rise as it goes. A newcomer enters with its members that pass,
if at least 2 do. A set under 2 members leaves. When all 64 slots are full, the set with
the least mean novelty makes room only for a newcomer with more; otherwise the newcomer
is refused. Between exact copies, the one already held stays.

**Size follows from the geometry.** Leverages sum to at most the hidden size (256), so at
most 512 members can each hold half. On the last checkpoint's bank, the rule would keep
439 of 1,446 members across 47 sets. Their novelty did not depend on age (rank
correlation -0.002), where the regrade's surprise did (0.50).

**Short check** (300 steps of omega's config, FineWeb only): members settled near 465,
mean novelty 0.54 held and 0.52 for newcomers. Once the 64 slots filled, about 80% of
newcomers were refused. The sift costs about 10 ms a step (1.5%).

**What could still go wrong: drift.** On a stationary random stream the rule is blind to
age (rank correlation 0.06) and refuses 96% of newcomers once full: the incumbents are
a well-spread frame and a typical newcomer is not. On a slowly turning stream, old
members sit in directions the stream has left, where nothing new can stand in for them.
Novelty then rises with age (0.22), and the 300-step check showed 0.32. Novelty
measures redundancy, not use. If `cache_novelty_age` keeps climbing in the run, the
next step is to re-encode the stored text with the current model, or to weigh novelty by
the read each set still gets.

## 9. Letting go of what the weights learned (`hinge_absorbed`)

Added 2026-12-27.

**Why.** In run 2e9fe2947 (`hinge_novel`, about 8,000 steps) the rule held: about 425
members, novelty unrelated to age (0.035), and the sets were worth 0.148 bits on
validation against 0.075 shuffled. But novelty cannot see the one way a member stops
being useful: the weights learn what it holds. Its stored correction stays as unlike the
others as ever, so it would stay forever. A fix should go as low as it belongs: the
document's own corrections for that document, the cache for what recurs across
documents, the weights for what the model can learn. The cache had a way in and no way
down.

**The test.** Every 256 training steps, between steps, the model reads each member's 16
tokens of text again, as a sequence of its own, in evaluation mode, and scores the
tokens at its end that it missed (stored at admission: the tokens between what the
position had read and what the next one had). It reads as many stretches of ordinary
text from the training batch the same way, each scored on as many tokens at its end. A
member scored at or under the ordinary median leaves and is counted as promoted. Both
sides are read alike, from 16 tokens with no document before them, so what decides is
how hard the missed tokens are for today's model against ordinary tokens.

**The enclave only admits.** In the same run, giving every write of a document the
running mean grade cost -0.0023 bits, and that number fell at all 7 validations: the
grades had come to hurt. `hinge_absorbed` writes every correction at the running mean
grade, and the enclave decides only what the cache admits.

**Short check** (300 steps of omega's config, FineWeb only): the four checks let 29%,
6%, 18% and 4% of the members go, 248 in all, and the members held were 1.0 to 1.4 bits
harder than ordinary text. A check costs about 1% of the training time.

**What could go wrong.** Read alone, 16 tokens lose their document, so a member whose
miss needed the document can look absorbed when it is not, or hard when the document
would have made it easy. Both sides lose the same context, which keeps the comparison
fair on average but not for every member. If Still Standing Out stays high while Promoted
stops, nothing is moving down; if Absorbed stays near 1, the bar is too easy.

**The first bar was one language's** (2026-12-28, run 903927174 at step 3,391). The
checks let 1,667 members go in the first 1,500 steps, then about 1% each. The 417 that
stayed cost about 2.9 bits more than ordinary text, and 66% of them were mostly
non-ASCII, almost all Chinese, in 22 of the 64 sets. A byte model that has read little
Chinese pays several bits on every Chinese byte, so no Chinese member could come under
a median of mostly English text, whatever the weights had learned about it.

**The lift.** Each window is now compared with itself: its lift is the mean bits on its
missed tokens less the mean on the tokens before them in the same window (at least 4,
or the member is not judged and stays). Ordinary windows are scored with the same tails,
and a member whose lift is at or under their median leaves. How hard the language is
cancels, since the head and the tail are in it alike, and the lean from the tail
having read more of the window is in the ordinary lifts too. On run 903927174's last
checkpoint, with FineWeb as the ordinary text, the old rule would let none of the 404
members go. The lift would let 25% of the Chinese members go and 15% of the ASCII ones.
The held lifts still stood above the ordinary ones (median 0.71 bits against -0.51).

## 10. Not built

- **Transfer.** How many later documents read each set, the direct measure of whether a
  set written for one document serves others.
- **Training on the cache.** The text of a dear set is an example worth seeing again.
  That turns the cache into a teacher.
- **One set made from many.** Documents that surprise the enclave in the same way could
  share a set. Measured in [cluster_weights.md](cluster_weights.md): at the same storage,
  groups across documents say far more about the next correction than stored examples.
- **Shipping it.** The cache is saved with the model, text included. A published model
  would publish that text, so private data must not be trained on with this profile.
