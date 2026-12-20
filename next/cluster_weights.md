# Cluster weights: a memory that gathers what it learned into groups

> Status: **built, on `--omega`, not run** (2026-12-20). `--fast-weights hinge_clustered`
> runs the groups beside the hinge; `cluster_smeans` runs them alone
> (`praxis/fast_weights/cluster_weights/`). Opened from the split of `fast_weights` into
> kinds (`praxis/fast_weights/base.py`), which leaves room for a second kind beside
> `hinge_weights`. The proposal: cluster what the model writes during its forward passes,
> let it read the clusters back as data about itself, and use s-means
> ([oscilloscope.md](oscilloscope.md), Test 6) to do the clustering.
>
> Short answer: worth having across documents. On a frozen checkpoint, 2,048 groups say
> about 20 times more about the next correction than 2,048 stored corrections do. In a
> short check with the model learning, they beat even 131,072 stored ones, and closing them
> cost 0.002 bits (Section 6). That is small. Inside a single document groups add almost
> nothing, and the thing to fix there was how the corrections are read (Section 4).
>
> Siblings: [support_vector_cache.md](support_vector_cache.md) (the cache this would
> stand beside), [hinge_fast_weights.md](hinge_fast_weights.md),
> [chirp_windows.md](chirp_windows.md) (the enclave the corrections come from),
> [predictive_states.md](predictive_states.md).

---

## 1. What it gives us

At every position the enclave guesses the next input from the current state. What it got
wrong is the correction. A group is a set of states that resemble each other, and what it
stores is the average correction made there, how many were made, and how badly they missed.

1. **A memory of all the text, at a fixed size.** The cache keeps one set per document and
   throws the rest away. A group takes in every correction and stays the same size. While
   the model holds still it keeps improving as text goes by.
2. **A lookup the enclave cannot make.** The enclave is one linear map. Groups let it say
   something different in each region of the state space.
3. **A record of the model's own mistakes.** Each group knows how often and how badly the
   model misses in its region. That is the part that reads the model back to itself.

What it does not give is new information. A group's answer depends only on the current
state and on training text, and both have already shaped the weights. The trunk may know
all of it. The case for groups is that they learn it in a pass or two, with no
gradient, and can go on learning as the model changes.

## 2. The measurement

The checkpoint is omega's `hinge_witnessed` run (8c37b9485, 6,144 steps). It read 696
chunks of FineWeb, 2 KB each, and its exit states and inputs were kept, 383 corrections per
chunk. The enclave was refitted on them in closed form, without its bend. Groups were made
from the first half of the file, sizes and scales were chosen on the next eighth, and the
table is the rest, so no document is on both sides.

*Explained* is the share of the correction's variance a memory predicts before the answer
arrives. *First* is how often the true next input beats every input already seen.

| Memory | Explained | First |
|---|---|---|
| None | 0% | 17.8% |
| **From other documents** | | |
| 2,048 stored corrections, drawn at random | 0.11% | 18.2% |
| 2,048 stored corrections, drawn from the worst misses | 0.01% | 17.8% |
| 2,048 groups, s-means | 2.09% | 22.1% |
| The same, reading several near groups softly | 2.19% | 22.3% |
| A network of the same size, trained 60 passes | 1.86% | 21.3% |
| The network and the groups | 2.79% | 22.8% |
| **From the same document** | | |
| All corrections, linear read (the rule in `hinge.py`) | 0.23% | 16.1% |
| All corrections, softmax read | 1.44% | 14.6% |
| The softmax read and the groups | 3.28% | 18.8% |

Other splits, with documents shuffled, gave the same order: three seeds put the groups at
2.07% to 2.27%.

**More text, same size:**

| Corrections seen by 2,048 groups | 8K | 16K | 33K | 67K | 133K |
|---|---|---|---|---|---|
| Explained | 0.15% | 0.33% | 0.74% | 1.44% | 2.09% |

It had not leveled off. On the shuffled splits, 65,536 stored corrections explained 1.4% to
1.5%, so the groups beat a store 32 times their size.

**Reading the mistakes back.** How badly a position will miss can be forecast from its
state, which is what the enclave does now:

| Forecast of the miss from | Variance explained, three seeds |
|---|---|
| The state | 14.4% to 14.8% |
| and the document's average miss so far | 14.4% to 14.8% |
| and the group's record in other documents | 16.8% to 17.3% |
| and the group's record in this document | 17.5% to 17.8% |

The document's average says nothing. The average over *similar* positions does. This is
the one place where groups inside a document helped.

**How to read the sizes.** The gains are real and small: 2% of what the enclave gets wrong.
The checkpoint was frozen. Section 6 asks whether groups keep up with a model that moves.

## 3. Which algorithms

| Algorithm | Explained | Verdict |
|---|---|---|
| Random hashing (as in `hinge_hashed`) | 0.04% | Groups have to follow the data |
| k-means, 3 passes | 1.84% to 1.91% | |
| k-means, 25 passes | 2.05% to 2.17% | |
| s-means, 3 passes | 2.07% to 2.27% | Start here, for the periodic refit |
| One streaming pass, plain | 1.43% to 1.64% | Start here, between refits |
| One streaming pass, s-means seeding and revival | 1.49% to 1.79% | Little better than plain |

(2,048 groups throughout, three shuffled splits.)

**s-means fits, as the refit.** It matches a long k-means in 3 passes, which is what it did
in Test 6. It needs the whole collection in front of it, and a training run sees text once.
So the two work together:

- **Streaming k-means** runs after every trained forward. Each exit state joins its nearest
  group and moves the center a little. Old counts fade at the enclave's rate.
- **s-means** runs now and then over a buffer of recent states, and recovers the quarter or
  so that streaming loses on a frozen model. At 133K states of width 256 it takes 0.1
  seconds on the local GPU, against 0.6 for 25 passes of k-means. At 8,192 groups it is
  0.3 against 2.2.

The port is plain PyTorch, with no custom kernels and no new package. The license is MIT.

**Not first:** clustering that invents groups as it goes (DP-means), soft mixtures and trees.
Each answers "how many groups", and 8,192 groups were only slightly better than 2,048 on
this much text (2.42% to 2.43%).

## 4. What the measurement says about the memory we have

- **Keep every correction, hits included.** Groups filled only by misses explained 1.40%,
  and weighting each correction by its miss explained 0.22%, against 2.09% for all. Choosing
  support vectors is the right idea for a store of examples and the wrong one for an average.
- **The worst misses are no better to store than random ones.** The cache admits a position
  for being surprising. By this measure that buys nothing. The cache has other jobs (its
  price, its receipts) that this does not test.
- **The read inside a document was too blunt.** `hinge.py` sums the corrections in
  proportion to a cosine, so unlike ones drown the few that fit. `hinge_sharpened` picks:
  a softmax over the fit, against taking nothing. On the same states, with the writes
  weighed by their verdicts, that took the share explained from 0.12% to 1.26%.
- **Taking nothing matters.** Without that choice a correction from the same document pulls
  the guess toward inputs already seen, which are the rivals, and `first` falls to 14.6%.
  With it, 18.1%, a little above no memory at all.

## 5. What was built

**Held per group**, as buffers no gradient reaches: the average state, the average
correction, how much worse than expected its positions are predicted, and a count. 2,048
groups at width 256 take the same million numbers as the cache.

**Write.** After the solve, from its exit loop. Every position joins the group whose
whitened state points most nearly the same way. Counts fade by 1% per forward. Plain states
explained half as much (1.06%).

**Read.** At every loop, a softmax over the groups. A hard choice would jump as the state
moves, and a jump can keep the loop from settling. Three things come back, through maps that
start at zero: the correction, shrunk by n / (n + 4); how badly such positions miss; how many
there were. The read stops at the state, so the model cannot bend its states to reach a
group.

**Refits are judged.** s-means remakes the groups from the last 131,072 positions, and for
8 forwards both sets predict text neither has seen. The better one stays.

**Beside the hinge.** `Together` (`base.py`) runs any list of kinds in one solve. The groups
use the hinge's enclave, so every position is graded once.

## 6. The comparison, live

Every eighth forward, before it learns from the text, each memory predicts the corrections:

| Line | What it is |
|---|---|
| groups | 2,048 averages |
| average | one average for every position |
| stored | 2,048 single recent positions |
| recent | 131,072 of them, 64 times the storage |
| network | 2,048 hidden units, trained by gradient, read by nothing |

**A short check** (omega's config, FineWeb alone, a plain optimizer, 600 steps of 4 chunks):

| Step | groups | average | stored | recent | groups above average |
|---|---|---|---|---|---|
| 60 | 2.4% | 0.1% | 0.5% | 1.1% | 2.3 |
| 120 | 6.6% | 3.5% | 1.4% | 2.5% | 3.1 |
| 300 | 5.9% | 4.1% | 1.4% | 2.7% | 1.8 |
| 480 | 3.2% | 1.7% | 0.2% | 2.5% | 1.5 |
| 600 | 1.7% | 0.1% | 0.0% | 1.5% | 1.6 |

- **The early growth is mostly not knowledge.** The enclave averages over 100 forwards, and
  early in training the model moves faster than that. It is then wrong in the same way
  everywhere, and one average catches it. Read the groups by their height above `average`.
- **What is left is steady, about 1.5 to 2%,** close to the frozen measurement, and above a
  store 64 times the size at every reading.
- **More text did not help here.** Full groups did no better than thin ones by the end. The
  growth in Section 2 needs a model that holds still.
- **s-means was a coin toss.** 56% of its refits were kept, and both sets scored alike. On a
  moving model streaming may be enough.
- **The network learned nothing,** at 0.0%. It saw each text once, under this check's
  optimizer. Section 2 is the fairer test of it.
- **The model uses the groups a little.** Closing them cost 0.0018 bits (standard error
  0.0002), being told the wrong group 0.0005. The sharper read inside a document was worth
  nothing yet (-0.0001).
- **Cost:** 3% of the step.

**What to read in a run**

| Card | What it says |
|---|---|
| Clusters: Cost of Closing Them | Bits lost without the groups, on validation text. The main number. |
| Clusters: Cost of the Wrong Group | Near 0 while closing costs something = any group will do. |
| Clusters: Which Memory Knows More | The table above. |
| Clusters: Do Bigger Groups Know More | A lasting gap = more text will still help. |
| Clusters: What S-Means is Worth, Refits Kept | Lines together, or half kept = drop it. |
| Clusters: Can the Model See a Miss Coming | The self-reading, with and without the groups. |
| Clusters: What the Document Itself Knows | by_verdict below the plain line = choosing the misses hurts. |
| Fast Weights: Cost of a Blunt Read | What the sharper read is worth. |

**What would end it.** The groups stay above `average` and closing them costs nothing. Then
the trunk already knew, and the groups are a slower copy of it.

## 7. Not built, and later

- **The groups as a text.** Each position's group is a symbol, so a document becomes a string
  over an alphabet of 2,048 that the model wrote about its own states. Which group follows
  which is a table of counts, and it could be read back the same way.
- **The groups on the planet.** The cache's world draws sets of one document each. Groups
  would be regions that grow.
- **Receipts per group.** [priced_effort.md](priced_effort.md) keeps what extra loops bought
  on each stored vector. A group would average that over thousands of positions.

## Sources

- Kocabay, Yüksel and Yalçın (2026), s-means: github.com/suayptalha/s-means.
- Shazeer et al. (2017) and van den Oord et al. (2017) are the nearest trained relatives:
  routing to experts, and codebooks learned by running averages.
