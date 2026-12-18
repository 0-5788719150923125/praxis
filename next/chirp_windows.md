# Chirp windows and the enclave: how long a correction lasts, and who is allowed to grade

> Status: **built as `hinge_enclave`, not run yet** (2026-12-18). Omega runs it inside
> `hinge_cached`, which adds [a cache that outlives the document](support_vector_cache.md). Opened from
> Figure 1 of Vicol and Mann's asymmetric chirplet paper (a windowed chirp with a
> sharp onset and a slow decay, found to fit EEG bursts better than the symmetric
> one), read next to the hinge fast weights
> ([hinge_fast_weights.md](hinge_fast_weights.md)). The proposal had three parts:
> put a chirp-window calculation where the hinge runs; do something CALM-like,
> drawing a window of samples and counting the chirps inside it; and look for a
> new axis of measurement, where support vectors leave position, time, magnitude
> and direction for consensus, voting, modes, harmonics and interference. A fourth
> part arrived during the reading: a "secure enclave", a witness that lives in a
> partition beside the main model, with a marginal approximation of how that
> region is supposed to behave standing between the two. A fifth came during the
> build: the same marginal accounting for the computation itself, position by
> position and loop by loop (Section 8).
>
> Short answer: build the enclave first. Omega's finished run shows the hinge
> selecting nothing: the main loss turned its predictor into one at chance, so
> every position writes. A predictor fitted apart from the main loss, on the same
> states, finds the true next input 10 times more often than chance. The window is
> the second piece: the corrections that matter are about 4 patches old or less,
> and the read has no notion of age today. The chirp itself (a frequency that
> changes inside the window) has no support in these signals. Agreement among
> corrections, the new axis, carries a small real amount. For computation, most of
> the waste is in the solve as a whole: it runs 32 loops and the last 12 to 16 buy
> nothing.
>
> Siblings: [hinge_fast_weights.md](hinge_fast_weights.md) (the module),
> [exact_solve.md](exact_solve.md) (solving for weights in closed form),
> [phase_draws.md](phase_draws.md) (the judge with detached inputs),
> [kuramoto_attention.md](kuramoto_attention.md) (agreement as a computation),
> [information_density.md](information_density.md) (the hum-and-chirp claim).

---

## 1. Where this lands

| Question | Short answer |
|---|---|
| Where does the hinge run? | In its own key/query/correction memory, added to the block's input at every loop of the solve. It is shaped like K/V attention and separate from attention's K/V. |
| Does it select support vectors? | No. Mean write weight 0.997. Giving every position a weight of 1 costs 0.0003 ± 0.0002 bits per byte. |
| Is the module worth anything? | 0.013 ± 0.001 bits per byte, as a memory that takes every write. |
| Can the grade be made real? | Yes. Fitted apart from the main loss: hit rate 9.0% against 0.9% chance. Trained through the read: 0.1%. |
| Is there a window? | Yes, and short. Writes up to 4 patches old (about 22 bytes) do everything the full history does. |
| Sharp onset, slow decay? | Yes in the loss per byte, one byte wide with a tail of about 3. |
| Chirps? | None found in the loss per byte. A trace in the grades, under one per 5 windows, with the mirrored shape doing as well. |
| Is there a margin on computation? | Yes, for the sequence: loops 17 to 32 of the solve buy 0.0014 ± 0.0008 bits. Per position it exists in hindsight and was barely predictable. |
| Does agreement among corrections add anything? | A little: 0.4 points of rank variance in the next patch's loss beyond the size of the recent misses and the recent loss. |

## 2. The paper

Vicol and Mann, "Asymmetric-Gaussian Chirplet Transform for EEG, by LLM-Guided
Search for Chirplets" (28th Mersivity / WaterHCI Symposium, 2026, pp. 55-60). Read in
full, with the authors' follow-up manuscript from the code repository.

- **The atom.** A chirplet is a window times a wave whose frequency changes at a
  constant rate: `exp(-d^2 / 2w(d)^2) * exp(i 2pi/L (c d^2 + f d))`, `d = t - t_c`.
  Theirs gives the window separate widths before and after the peak.
- **The transform.** Matching pursuit: pick the dictionary atom that best matches
  the signal, refine it, subtract it, repeat.
- **Result.** 4.6% lower reconstruction error on held-out EEG, better on 88% of
  epochs. Richer atoms reach 10.4% at 7 parameters and stop there (10.7% at 8).
- **The gradient is what makes it work.** With finite differences in place of the
  exact gradient, every richer atom is about 20% worse than the plain one.
- **The seeding trick.** Start each new parameter at the value where the atom is
  the old one, search the old dictionary, and let the gradient move it.
- **What did not carry over.** In the 30-family screen the window's shape mattered
  and the phase law did not. Two real classification tasks gained nothing; only a
  synthetic task whose label was the atom's shape did. In the follow-up the same
  atom gains 2.4% on new recordings.
- **Novelty.** Asymmetric chirplets existed for ultrasound (Demirli and Saniie,
  2010, 2014) and seismic data (Bossmann and Ma, 2015), as the follow-up says.

## 3. What the finished run shows

Omega with `hinge_witnessed`, run `8c37b9485`, step 6,144, on 64 FineWeb windows
of 2,048 bytes (about 370 patches each). Costs are bits per byte lost, with
standard errors over windows.

| Change | Cost |
|---|---|
| module off | +0.0130 ± 0.0012 |
| corrections off, witness kept | +0.0042 ± 0.0007 |
| each row reads another row's witness record | +0.0007 ± 0.0003 |
| **every grade replaced by 1** | **+0.0003 ± 0.0002** |
| only writes 1 patch old | +0.0017 ± 0.0005 |
| only writes up to 2 patches old | +0.0010 ± 0.0005 |
| only writes up to 4 patches old | +0.0002 ± 0.0004 |
| only writes up to 64 patches old | -0.0003 ± 0.0002 |
| only writes at least 5 patches old | +0.0007 ± 0.0003 |
| only writes at least 65 patches old | +0.0018 ± 0.0005 |

1. **The grade is dead.** The true next input ranks at the 51st percentile of the
   inputs already seen. The prediction points away from all of them equally
   (cosine -0.26 to the next one, -0.26 on average to the rest). Cross-entropy
   reaches the predictor only through the read, and nothing in that path rewards
   predicting well. A predictor that always misses makes everyone write, which is
   where training left it.
2. **The witness records a constant.** Swapping its record between documents costs
   almost nothing, while the module loses most of its value when the witness's map
   goes with it. The map works as a bias. Its testimony comes from a dead grade,
   so there was nothing to record.
3. **The temperatures drifted.** They parted (11.5 to 36.7) while pooling them
   cost 0.00004 bits or less at every validation, the sign-step drift the hinge note
   warned of.

## 4. The enclave

A secure enclave is a region the host can call and cannot alter: private state, a
narrow interface, and a guarantee about which code ran. The witness had the first
two. The run shows the gap: the grade was computed outside, by weights the main
loss could move. Real enclaves have the same limit, since they vouch for their
code and say nothing about the inputs the host hands them.

**The change: the grader moves inside.** The predictor `P` becomes state, updated
the way the constellation is, by running averages in the forward pass and never
by gradient. With centered states `h_s` and centered, normalized next inputs
`x_{s+1}`:

    C_hh <- 0.99 C_hh + 0.01 mean(h_s h_s^T)
    C_hx <- 0.99 C_hx + 0.01 mean(h_s x_{s+1}^T)
    P     = (C_hh + lambda I)^-1 C_hx

One 256 x 256 solve per trained forward, after the solve's exit, so the predictor
is one fixed function inside a solve and the loop keeps its fixed point. There is
no loss to weigh against cross-entropy and no learning rate. `lambda` is a fixed
fraction (0.01) of the mean eigenvalue.

Tested on the finished run by fitting `P` once on 32 rows and reading the other 32:

| | trained through the read | fitted apart |
|---|---|---|
| percentile of the true next input | 51 | 75 |
| hit rate (chance 0.9%) | 0.1% | 9.0% |
| loss of the patch when hit / missed | 3.40 / 2.05 bits (16 hits) | 1.40 / 2.11 bits |

**The grade becomes a rank.** With hundreds of candidates, a hinge against the
single best one still lets 91% of positions write. The share of seen inputs that
beat the true one is zero for the same 9% and small for many more:

| Grade | Effective writers | Rank correlation with the patch's loss |
|---|---|---|
| the run's | 0.985 | - |
| best competitor (hinge at margin zero) | 0.91 | +0.12 |
| share of competitors that win | 0.49 | +0.27 |

It has no width to learn and no temperature to drift. It is also the causal rank
the Titans write gate ended on, the only bar that survived there.

**The approximation in between.** Position `t` cannot know its own verdict: the
answer arrives with `t + 1`. The main model's side can hold a forecast of it, a
second regression of the same kind, from the state to the enclave's verdict. Two
things can then cross the boundary:

- the forecast itself, available now: how badly this position is about to miss;
- verdict minus forecast, available one step later: only what the main model's
  picture of the enclave got wrong. That is the marginal part.

A forecast fitted on 16 rows and read on 16 others correlates with the coming
verdict at +0.24 (two standard errors: 0.03), so it exists. Subtracting it changed
the verdict's link to the loss from +0.24 to +0.23: the difference is no more
informative than the verdict on this read. Send both and let the swap costs say.

The shape is known. A predictor chasing a branch the gradient cannot reach is
BYOL and SimSiam; using its error as the signal is random network distillation
(Burda et al., 2018).

**What it cannot promise.** The states fed in still come from the main model, so
it can shape what is graded. It can no longer switch the grading off by breaking
the grader.

## 4a. Bending the line with support vectors

The question: how can support vectors that stay out of the computational graph be
bent to a purpose while the model runs? In a support vector machine the support
vectors never move. They are stored examples, and the line is a weighted sum of
them:

    P_doc = P + sum_{s in misses} alpha_s z_s (truth_s - rivals_s)^T

`z_s` is the whitened state, `truth_s` the input that came, `rivals_s` the mean of
the seen inputs that beat it. A position that was not beaten has `alpha_s = 0`.
Changing the multipliers bends the line, and no gradient is involved. This is the
multi-class passive-aggressive rule (Crammer et al., 2006, from memory): do nothing
when the answer wins, and make a small corrective step when it loses.

Read at position `t`, the sum is `sum_s alpha_s (z_s . z_t)(truth_s - rivals_s)`: a
causal K/V read whose keys are states, whose values are truth minus rivals and
whose weights are the multipliers. K/V space is where the line bends.

Tested on the finished run. The predictor starts each of 32 held-out documents
fresh and bends as it reads. Ranks are the share of competitors that beat the
truth, so lower is better; the last column uses 512 inputs from other documents, which
a rule cannot satisfy just by avoiding whatever it has seen.

| Rule (step 0.1) | Hits | Rank among seen | Rank among other documents' |
|---|---|---|---|
| fixed line | 9.2% | 0.249 | 0.214 |
| toward the truth only | 8.1% | 0.265 | 0.206 |
| away from the best rival only | 11.1% | 0.234 | 0.225 |
| toward the truth, away from a random seen input | 8.9% | 0.244 | 0.209 |
| **toward the truth, away from the rivals** | 9.9% | 0.234 | 0.205 |
| the same, in one parallel pass | 9.8% | 0.234 | 0.206 |

Standard errors of the changes: hits 0.1 to 0.2 points, ranks 0.001 to 0.003.

- **Both sides are needed.** Pulling toward the truth alone makes predictions look
  like the past and loses to it. Pushing away alone wins hits by avoiding the past
  and gets worse everywhere else. Only the pair improves every column.
- **The misses carry it.** With least-squares updates, weighing by the grade hurt
  less than the same weights moved to other documents' positions, and updating on
  the easy positions hurt most. Those one-sided updates all lost to the fixed line.
- **The gain is small, and the step matters.** At step 0.3 the one-pass form loses
  hits (8.4%). The fixed line explains 2% of the next input's variance, and bending
  does not change that much.
- **The memory built so far is one-sided.** Its values are truth minus prediction.

Built into `hinge_enclave` as the one-pass rule, with the line held straight as an
in-run comparison.

What can be set from outside, without training: the multipliers (how hard to bend),
the target (what counts as the truth), and the stored set itself, since adding a
support vector adds a behavior and removing it removes exactly that one. The second
is the open door: the same rule with a chosen target in place of the next input
bends the line toward a purpose. That is untested.

Whether the model would use a bent line is unknown. self_edit found that fitting
the prefix was redundant with attention ([self_edit.md](self_edit.md)).

## 5. The window

The read averages every earlier correction with no regard to age. The missing
factor is a kernel over lag, one width per head:

    r_t = sum_{s<t} g_h(t - s) w_s (q_t . k_s) e_s / (1 + sum_{s<t} g_h(t - s) w_s)
    g_h(lag) = exp(-lag^2 / 2 W_h^2)

This is Figure 1(b) at its limit. A correction cannot be read before it is
written, so a causal memory's window has no left side: an instant onset, then
decay. The asymmetry comes from causality, where the paper had to discover it.

- **Widths.** A ladder across the 8 heads (1, 2, 4, ... 128 patches), learned from
  there. One head per scale is the dictionary; the gradient is the refinement.
- **Cost.** One `[heads, length]` table; the module already forms every `(t, s)`
  pair.
- **Prior art.** ALiBi's per-head distance penalty and RetNet's per-head decay are
  this kernel on attention. The new part is only where it sits.
- **Ceiling.** On the finished run the corrections are worth 0.004 bits and a
  window changes that by thousandths. A window is worth having once the grade
  selects something.

## 6. The chirp, and counting them

**Count.** A window of 256 values, 42,240 atoms, 8 rounds of matching pursuit. An
atom counts when it removes more energy than the best atom does in 95% of
surrogates, which are the same signal with its Fourier phases redrawn: same
spectrum, no bursts. Pure noise scores 0.03 to 0.06.

| Signal | Symmetric | Sharp onset | Mirrored |
|---|---|---|---|
| loss per byte (448 windows) | 0.04 | 0.04 | 0.05 |
| loss, 8-byte means (63) | 0.22 | 0.21 | 0.25 |
| the run's hinge gap (64) | 0.22 | 0.20 | 0.25 |
| the fitted grader's gap (32) | 0.12 | 0.12 | 0.19 |

Allowing the frequency to change gains no more on the real signals than on their
surrogates (p from 0.2 to 0.8). The detector counts 0.66 when one chirp holding
20% of a window's energy is planted, and 0.16 at 10%, so weaker chirps would be
missed.

**What is there.** The loss per byte is strongly one-sided in time (skew of its
steps +0.31, surrogates 0.00). Around a peak the mean loss runs 2.1, 1.8, **8.5**,
2.5, 2.5, 2.3, 2.2: up in one byte, back within about 4. The window is in the data.
The wave inside it was not found.

**If the phase is wanted anyway.** Two facts for whoever builds it:

- RoPE cannot express a chirp. A constant frequency splits into one rotation per
  position; `(t - s)^2` has a `ts` cross term and does not. This module can, since
  it holds the full `(t, s)` table.
- The obvious seed is stuck. With a real cosine, the gradient of the frequency and
  the chirp rate at zero is exactly zero. Rotating each correction in pairs of
  dimensions gives a nonzero one (checked numerically). This is the paper's lesson
  about seeding at the neutral value, with the catch it hides.

**The CALM-like version.** The witness's history is a running mean of codes, which
is blind to order: ten misses in a row and ten spread out look alike. Correlating
the trailing window of grades with a fixed bank of one-sided atoms would hand over
onset, decay and rate. The counts above say there is little to read yet. Repeat the
count once the enclave's grades come from a run trained with them.

## 7. The new axis

Position, time, magnitude and direction belong to one correction. Consensus,
voting and interference are properties of a set, and no single correction has
them. That is a precise sense in which the axis is new. It is computed from the
same corrections, so it adds no information; it makes a relation available that
the model would otherwise have to work out.

The smallest version is the length of the mean of the last `n` unit corrections:
1 when they all point one way, about `1/sqrt(n)` when they are unrelated. It is
the Kuramoto order parameter.

On the fitted grader's corrections (last 8, 11,070 positions) it averages 0.43
against 0.35 for random directions. The size of the recent misses and the recent
loss explain 3.8% of the rank variance in the next patch's loss; adding agreement
makes it 4.2%. The gain is several times the noise level for independent samples;
neighboring positions are not independent, so the true margin is smaller.

The read cannot show this today: its length mixes how much was written with how
well it agrees. Handing the agreement over on its own, per head, costs one number.

Two details decided by measurement while building. Agreement is taken as the mean
cosine between two different corrections, which reads 0 for unrelated ones however
many a window holds. And every correction gets one vote: on rows the fit never
saw, agreement adds 0.45 points to the variance explained with equal votes and
0.11 with votes weighed by the grades.

## 8. The margin on computation

A selection rule based on marginal cost should cover every margin, and one runs
along position and time. The economic form: spend one more unit of computation
where the loss it removes is worth more than it costs. A support vector is then a
position whose answer would change if the computation were skipped, and stopping
early is what happens to the rest.

The solve is where this can be read, since it already spends in units: one loop
over the block for every position, until the state of the whole sequence stops
moving (tolerance 1e-2) or 32 loops are spent. Measured on the finished run, 48
FineWeb windows, against the full solve:

| Stop after | Loss above the full solve (bits per byte) |
|---|---|
| 1 loop | +0.114 ± 0.005 |
| 4 | +0.051 ± 0.003 |
| 8 | +0.010 ± 0.002 |
| 12 | +0.007 ± 0.001 |
| 16 | +0.0014 ± 0.0008 |
| 20 | -0.0003 ± 0.0004 |
| 24 | -0.0001 ± 0.0003 |

1. **For the sequence, the margin is plain.** By its last steps
   almost none of the run's solves met the tolerance, so nearly every one paid for
   all 32 loops. The
   state was still moving and the answer had stopped improving. The tolerance asks
   whether the state has settled; the marginal question is whether the loss has.
2. **For single positions, it exists in hindsight.** After 6 loops, freeze the
   half of the positions that later loops turn out to help least, and the loss
   ends 0.008 *below* the full solve. This choice uses the answers, so it is a
   ceiling no causal rule can reach: 36% of positions are hurt by the later loops,
   and part of that is luck.
3. **Foresight got little of it.** The same half, picked without the answers:

| Rule for freezing half, after 6 loops | Loss above the full solve |
|---|---|
| random | +0.018 ± 0.002 |
| least still moving | +0.014 ± 0.002 |
| least gain forecast from the state (ridge, fitted on other rows) | +0.015 ± 0.002 |
| input most like one already seen | +0.021 ± 0.002 |
| least gain, in hindsight | -0.008 ± 0.001 |

The last-but-one row is the nearest per-position version of "how much of this
window is the same as before": a repeated input was expected to need less work,
and it needs no less. The contextualization index itself compares one unit's states
across many contexts, so it is a property of a population of occurrences and
cannot be read for one position as the sequence runs.

**What follows.** A stopping rule on the loss for the whole sequence looks worth
about half the solve. The way to build it without a tuned number: keep the marginal
curve above as a validation reading, and stop at the first loop after which the
remaining ones buy less than their own standard error. Training at that budget is
a different question, because a model trained to 32 loops was the one measured. The
per-position version should wait for a better forecast than these.

Known neighbors, from memory: adaptive computation time (Graves, 2016) learns a
per-position halt with a ponder cost; confident adaptive language modeling
(Schuster et al., 2022) exits layers early per token; mixture-of-depths (Raposo et
al., 2024) routes a fixed share of tokens past a block.

## 9. The build: one run

`--fast-weights hinge_enclave`, on omega in place of `hinge_witnessed`
(`praxis/fast_weights/enclave.py`, `hinge.py`):

1. The grader as running statistics (Section 4), with the rank grade. The averages
   are plain means for the first 100 updates and 0.99 after. An update that is not
   finite is dropped.
2. The forecast comes out of the same solve, as one more output. Forecast and
   surprise cross through a map of their own, beside the witness.
3. One-sided windows on a ladder of widths across heads (Section 5), scaled so the
   newest write always counts in full. A head whose width drifts to zero then still
   reads that one.
4. Agreement per head, one vote per correction (Section 7).
5. The line bends with each document's misses (Section 4a).

No phase, and nothing from Section 8. The same run carries exact arithmetic the
model steers ([operators.md](operators.md)), a separate module with its own reads.

Checked before any run: the module as built, fed the finished run's states online,
gives the offline numbers on other rows: hits 9.1%, effective writers 0.49,
forecast correlation 0.24. Steps cost the same as without it (0.17 s uncompiled).

| Reading | What it says |
|---|---|
| Next-input hits against chance | The grader works. At chance = stop here. |
| Cost of equal grades | Whether selection is used. Every write gets the running mean grade, so the total written stays the same on average. The run above, with grades set to 1: 0.0003. The number to beat. |
| Cost of ignoring age | Whether the windows are used. Each reader keeps its total and spreads it evenly. |
| Cost of a straight line | Whether the bend is used, beside hits before and after bending. |
| Enclave swap cost | Whether another row's forecast, surprise and agreement do as well. |
| Swap cost, module off | The total. The run above: 0.013. |
| Chirp count on the grades | Section 6, repeated offline on the finished run. |

**What would end it.** Grades that track the loss, and a cost of equal grades that
stays at zero: a working hinge the model has no use for, and self_edit's
redundancy result for the third time.

## 10. Open questions

- The fit was done once, on a finished model. Trained from the start, the states
  will move under the predictor; 0.99 may be too slow.
- A rank changes in steps, so the loop map has small jumps. Whether that slows the
  solve is in the convergence readings; 25 training steps showed no sign of it.
- Does the main model learn to make its states easy to grade? Hits rising while
  the loss does not improve would show it.
- The correction `x_{s+1} - p_s` changes meaning once `p_s` is a real prediction:
  it becomes what was surprising about the input. The run's corrections were
  mostly the input itself.
- With several documents in one row, windows and statistics have to respect
  document boundaries, as the module's reads already do.

## 11. Sources and files

- A. Vicol and S. Mann, 2026: doi.org/10.5281/zenodo.20361445 (proceedings);
  project page mersivity.com/research/asymmetric-chirplet.htm; follow-up
  manuscript and code at github.com/Libritor/adaptive-chirplet-transform.
- S. Mann and S. Haykin, "The chirplet transform", IEEE Trans. Signal Processing
  43(11), 1995.
- From memory, not searched: ALiBi (Press et al., 2021), RetNet (Sun et al.,
  2023), BYOL (Grill et al., 2020), SimSiam (Chen and He, 2021), random network
  distillation (Burda et al., 2018).
- Scripts and logs: `build/probe_logs/chirp_windows/` (not in git).
