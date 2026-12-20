# Ghosts at the cache's door: an answer has to beat itself in the wrong seats

> Status: **built, on `--omega`, not run** (2026-12-18). `--fast-weights
> hinge_ghosted` (`praxis/fast_weights/hinge_weights/ghosts.py`). Opened from the ghost features
> ([ghost_features.md](ghost_features.md)): a non-degenerate algebra moves and
> sign-flips a block of weights without losing anything, so it offers a third way in
> or out of the enclave, and a Siamese module could learn to tell those ghosts from
> a version the model has edited.

---

## 1. What a ghost is good for

The support vector cache ([support_vector_cache.md](support_vector_cache.md)) had no way
to know whether what it says means anything. Its first run priced every set at 0. Cost
of Closing It says whether reading helps. It does not say whether the answer fits the
position that asked.

A ghost of an answer holds the same numbers, moved and sign-flipped by one of the three
quaternion units. Its size is the same, and it stands at a right angle to the original,
always. So it is the answer with one thing taken away: which number sits where. An answer
that cannot be told from its ghosts carries nothing but its size.

---

## 2. What was built

What the exchange answers leaves the cache in five versions: as it is, as the model edits
it, and as three ghosts. A judge with one tower for all of them scores each against the
state. A hinge passes on the best, and a version that trails by the margin has no say. The
shares add to one, so an undecided judge averages vectors at right angles and little gets
through. A ghost that wins is passed on as well: the map behind the door reads it as a
second set of weights that costs none, which is what a ghost feature is.

The judge learns from the stored vectors alone. Each holds a state and the correction the
enclave made there, so the truth is known.

| Lesson | The winner has to be |
|---|---|
| The true correction, its three ghosts, three corrections made elsewhere | the true one |
| The five versions of what the other sets answered, the vector's own set closed | the one nearest the truth |

The margin is how much further from the truth the loser is. Versions that are equally
wrong owe each other nothing, so nothing is learned from an answer that is all noise.

The model's loss trains the edit and never reaches the judge. A grader trained through the
main loss stayed at chance before, and one fitted apart from it worked
([chirp_windows.md](chirp_windows.md)).

---

## 3. The way a judge could cheat

It could learn what a ghost looks like and never read the state. So both sides of every
pair are turned by the same random unit first, and each version of a correction is the
right one as often as it is a decoy.

That closes the cheat only halfway. Where states have something in common, and corrections
have too, the judge can see which way round each side is turned and match the two. Fitted
on pairs that had nothing to do with each other, it beat the ghosts all the same. It had
learned where corrections sit in general. So there are two readings:

- **Seats.** The truth beats its three ghosts. What all corrections share is enough.
- **State.** The truth beats three corrections made elsewhere. Only an answer that belongs
  to its state can.

Both are also read on each new set before any lesson has used it. Chance is 1 in 4.

The state goes through a map of its own before the shared tower. Without it the judge
compares a state with a correction as if they were the same kind of thing, and on made-up
pairs with a real relation it was right 73% to 95% of the time against 97% to 98%.

---

## 4. What to read

| Card | What it says |
|---|---|
| Ghosts: Does the Answer Belong to the State | its new line above 0.25 = a stored correction says something about its own state |
| Ghosts: Is the Answer in the Right Seats | the easier half |
| Ghosts: How Close to the Truth | plain, edited, picked, with the ghosts as the floor |
| Ghosts: Who Wins at the Door | which version the judge prefers on real text |
| Ghosts: How Much Gets Through | 1 = one version whole, near 0.5 = undecided |
| Ghosts: Size of the Edit | 0 at the start |
| Ghosts: Cost of a Ghost Answer | 0 = the model uses only the answer's size |
| Ghosts: Cost of Skipping the Judge | positive = the judge's choice is better than the plain answer |
| Ghosts: Cost of Removing the Edit | positive = the edit is used |

**First check** (omega's real config, 31 steps): new sets, seats 0.31 and state 0.25, so
nothing yet about the state. The edit is nearer the truth than the plain answer (cosine
0.08 against 0.03). The whole cache still looks like one set to its own reader. Far too
early for a conclusion.

**What would end it.** The new line of the state card stays at 0.25 through a real run:
stored corrections say where corrections sit and nothing about the case they came from.
Then the cache is an average with extra steps, and the receipts in
[priced_effort.md](priced_effort.md) are what is left of it.

---

## 5. Not built

- Ghosts on the way in: the position opens the exchange four times, once per unit, and the
  answers are turned back. Agreement among them would be a reading of confidence at no
  extra weights, for four times the hops.
- The judge's margin as one of the marks a stored vector keeps its receipts under, so that
  effort could depend on how sure the cache was.
- The fold of [folded_eight.md](folded_eight.md) and the ghosts use the same quaternions. A
  unit is the place on that sphere where a ghost stands. Nothing connects the two yet.
