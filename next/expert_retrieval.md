# Retrieved experts in a loop solved to its fixed point

> Status: **built as `--ffn-type peer_held_glu` with `--expert-bank 65536`, on omega**
> (2027-01-02), not yet run. The first run, `peer_held` with rank-one experts,
> collapsed onto a few hundred experts and lost its solve (section 6). `peer_held`
> and `peer_continuous` stay registered beside it.
> Opened from omega's shape: one block runs up to 32 times, and a dense feedforward
> is the same function at every loop. A PEER feedforward (arXiv:2407.04153) asks a
> large bank of rank-one experts by product keys and runs only the few it picks, so
> the bank can be large at a fixed cost per position, and the state can reach
> different experts as the solve goes on.
>
> Short answer: it fits in memory and trains, but a pick at every loop keeps the
> solve from settling. Picks made at a few loops and held in between let it settle.
>
> Siblings: [switching_equilibria.md](switching_equilibria.md) (the solve),
> [priced_effort.md](priced_effort.md) (the sales the picks follow),
> [support_vector_cache.md](support_vector_cache.md) (the other memory omega reads).

---

## 1. The bank

65,536 experts (256 keys per half), 8 per head, 8 heads: 64 experts per position,
about 34M parameters in two banks, which are lookups and train off Muon. In a check
on omega's config (FineWeb, batch 4 x 2,048 bytes), peak memory was 4.1 GB. A bank
of a million would need sparse gradients and an optimizer that takes them; none here
does.

## 2. Why a pick at every loop fails

A pick is a hard choice. Where a pick flips between loops, the loop's function jumps
and the solve cannot settle on it. The earlier omega runs' last movers already sat on
the edges of hard picks.

**Continuous weighting** (`peer_continuous`). Each expert's weight is its sigmoid
score times its lead over the first expert left out, as a share of the leader's lead,
so an expert enters and leaves the picks at weight 0, and the output is continuous in
the state. It is not enough. The query is normalized across tokens, which takes away
what all positions share, so a small move of the state is a large move of the query,
and the best 9 of 65,536 scores lie close together. In a 320-step check a fifth of
the picks were still changing at the last loop, carrying about 15% of the weight, and
from step 240 on no solve converged: every one ran all 32 loops.

## 3. Picks held between purchases (`peer_held`)

A forward picks its experts at its first loop and after 1, 2, 4, 8 and 16 loops, the
same rhythm as the effort market's sales, and holds them in between. Every loop still
scores the held experts with its own query, with the same continuous weights. Between
picks a loop is a smooth function of its state. In the same 320-step check, solves
converged 80 to 100% of the time in 8 to 15 loops, and the loss followed the same
path.

Only the last loop of a forward gets a gradient, so only the experts picked for it
learn. A solve that stops at a sale runs one last loop that picks anew, so a share of
the last loop's picks are new ones.

## 4. What to read

- **Bank Used**: the share of experts picked at the last loop, per report. About a
  fifth per 40 steps in the check. Low for good = most experts never learn.
- **Picks Changed at the Last Loop**, **Weight on Changing Picks**: how much rides
  on fresh picks.
- **Expert Retrieval: Permuted Cost** (validation): every pick read through a fixed
  permutation of the bank, the same at every loop. What the match between keys and
  experts is worth.

## 5. Also fixed

The query norm (running statistics, committed between forwards) took a depth that
did not rise as a new forward. Under the solve every loop presents the same depth, so
it committed between loops, and each loop was a slightly different function. The
decoder now tells it where forwards start.

## 6. The first run, and the optimizer under it

Run d806bf871 (`peer_held`, 13,300 steps) kept lowering its loss (validation 1.67 to
1.30), but Bank Used fell from 40% to 0.2% of the bank, and from step 8,500 the
solve stopped settling: converged 0.98 to 0.3, loops 8 to 25, contraction 0.3 to
0.8. In the last checkpoint the median expert's `down` norm was 1.4 and the largest
3,511; the 200 largest held 71% of the bank's norm.

The banks sit on the Lion secondary with `cautious=True`. A cautious update zeroes
each element that disagrees with its gradient and scales the rest by
`numel / kept`. On a bank, the rows not read in a step have no gradient and count as
disagreeing, so the few rows read took steps hundreds of times the learning rate,
and the fewer experts were read, the larger the factor. Lion at 6e-4 over 26,624
steps cannot otherwise move an element past 16. `praxis/optimization/cautious.py`
now counts only the rows a step read; a dense gradient is scaled as before.

Only the last loop's picks get a gradient: the state is detached at each loop's
start, so earlier loops shape where the last one starts but send nothing back to the
experts they read. Held picks soften this: the last loop mostly scores experts
picked at loop 8 or 16.

Omega now runs `peer_held_glu`: each expert is a GLU, a third bank for its gate, so
at 65,536 experts the feedforward holds 50M parameters.

## 7. Not built

- **Sparse banks.** A million experts need sparse gradients and a row-wise optimizer
  (see the deferred sparsifier in the code's history).
- **Picks from the loop-invariant input.** One pick per forward from the injected
  input would make the loop smooth everywhere, at the cost of choosing before
  attention has read anything.
