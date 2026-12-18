# The folded eight: a memory of order, read coarse to fine

> Status: **built, on `--omega`, not run** (2026-12-18). `--winding figure_eight`
> (`praxis/winding/`). Opened from a picture: a figure-eight whose knot is kinked
> into a corner, so that one loop stands up out of the other's plane, each side
> moves by its own rule, and a single number carries a point round both. The same
> picture shows a world on a ribbon with a second world seen through the mesh on
> its back, the two driven by one camera. The paused crossing
> ([figure_eight.md](figure_eight.md)) destroys what meets at the knot. Here
> nothing collides: two routes share a point and leave it in different directions.

---

## 1. What the fold buys

Take one number per step. Above zero it is a turn round the first loop, below zero
a turn round the second. Where a point ends up is the product of its turns.

| | Drawn flat (one axis, opposite ways) | Folded (two axes) |
|---|---|---|
| Different ends after 14 trips, 16,384 lists | 15 | 16,384 |
| Two worlds summed into one picture: frames needed to part them | never all | 3 |
| The same with the dial unknown, 8 frames, 1% noise: error | 34% | 0.6% |

- **Order.** Turns about one axis add up, so a flat eight counts how often each way
  was taken. Turns about two axes do not commute. The trips round a figure-eight
  form the free group on two generators, and two turns about perpendicular axes by
  the angle whose cosine is 1/3 represent it exactly: no two lists end in the same
  place (Swierczkowski). Folding by 5 degrees already keeps all 1,024 lists of 10
  trips apart.
- **Two worlds.** One frame of a sum cannot be parted. Motion parts it, if the two
  move by different rules. On one axis, whatever lies along the axis stands still
  in both worlds and stays mixed.
- **The third axis.** With perpendicular loops, the component along the axis that
  belongs to neither is there only because of order: first-then-second gives it one
  sign, second-then-first the other.

**The limits.** The dial says where on the curves the point is. The shapes of the
curves are in the weights. Ends crowd together by about 1.8 times per trip, so at
float32 one route can hold about 30 trips, and fewer under noise. A space with
negative curvature has room for that branching, and a sphere does not. The turning is
known mathematics, and products of rotations as a recurrent state have been built
before. What has not been checked against the literature is the rest of this note.

`tools/probe_gear_order.py` had met the same line from the other side: turns on a
shared axis scored 2% on a task where order matters.

---

## 2. What was built

**The route.** Each patch sets 16 dials from the decoder's input. The widest can turn
90 degrees in one patch and the narrowest about 6, so some groups forget within a few
patches and some carry over hundreds. The fold is learned per group and starts at 90
degrees. The route is one fact about the text for the whole solve: a state that turned
on every loop would never settle.

**Coarse to fine.** The way from any patch to any later one can be read from the
running products, so a position can look at its route as coarsely as it likes:

| Rung | What it sees |
|---|---|
| 1 | the whole route since the document began, as one turn |
| 2 | 8 points on it, 16 patches apart |
| 3 | 8 points, 4 apart |
| 4 | 8 points, 1 apart |

**The hinge selects the coarseness.** The looks are a ladder (`praxis/ladders.py`) in
the market of [priced_effort.md](priced_effort.md). Stored support vectors keep what
each look bought, in bits, and a position like them bids accordingly.

**The hinge selects the pattern.** A look goes through a constellation, 8 signed
weights, from a bank of 8 that starts as noise and is shared by every coarseness. The
best match has full say, and one that trails by more than the margin has none. Three
voices put the question: the state, what the stored vectors answer that state at the
sale, and what the coarser look found. So a coarse look decides what the next one looks
for.

What a look finds returns through a map that starts at zero.

**The market changed with it.** Ladders now take turns being tried, one per full
solve, so selling more kinds of work does not make a step slower. The price is that
each kind gets receipts less often.

---

## 3. What to read

| Card | What it says |
|---|---|
| Winding: Cost of Losing the Route | 0 = the route is not used |
| Winding: Cost of Flattening the Fold | positive = it is used for order |
| Winding: The Fold | a fall toward 0 = training undoes the fold, and counting was enough |
| Winding: Coarseness Chosen | how fine a look each budget ends in |
| Winding: Do the Receipts Forecast | the cache has to beat the state alone |
| Winding: Patterns Chosen by the Stored Vectors, Cost of Unadvised Patterns | whether the support vectors do the selecting |
| Winding: Points in a Constellation | noise (about 4 of 8) becoming something |

**First checks** (omega's real config, about a minute each, on text it trained on):

| | 43 steps | 38 steps, ladders taking turns |
|---|---|---|
| Cost of losing the route, bits per byte | -0.0002 | 0.028 |
| Cost of flattening the fold | 0.0007 | 0.010 |
| Cost of unadvised patterns | -0.0015 | 0.002 |

The two disagree, so this is only a sign that the reads are connected and can be used.
A step takes about 15% longer than without the route, and the peak memory goes from 3.6
to 4.4 GB.

**What would end it.** The route's cost stays at 0 while the rest of the model
trains: attention and the byte convolutions already give the model what order it
needs. Or the route is used and flattening it costs nothing: a count was enough, and
the fold is decoration.

**A fair warning about the flattening card.** It removes the fold from a model trained
with one, so part of its cost can be surprise and not order. The Fold is the cleaner
reading, since training is free to lay it flat.

---

## 4. Not built

- Dials read from the settled state, so that thinking moves the route.
- A hyperbolic route (`SL(2, R)` for the unit quaternions), which has room for longer
  lists and has to be kept from overflowing.
- Constellations drawn as pictures on the Dynamics tab.
