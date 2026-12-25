# Operators: a loop between the model and computation it cannot reach

> Status: **built as `--operators arithmetic` (ran once: Section 6) and `arithmetic_shown`, which
> replaces it on omega, not run yet** (2026-12-22).
> Opened from a proposal called "Markipliers": a recurrent operator that is half
> differentiable. It goes into an enclave and comes back, K times; the values in the
> enclave change on their own; only the backbone trains. The example given was to
> turn every number 5 in a text into a predicted operator that multiplies, divides or
> adds what stands on either side of it, so that a loop crosses between the discrete
> (text, numbers, symbols) and the continuous (the vector sequence).
>
> Short answer: the loop is built, with exact arithmetic inside. The model picks an
> operator, the enclave applies it to the last numbers in the text, the digits come
> back, and the model picks again. This note is also where further experiments in the
> family start (Section 5).
>
> Siblings: [chirp_windows.md](chirp_windows.md) (the enclave this grew out of),
> [hinge_fast_weights.md](hinge_fast_weights.md),
> [exact_solve.md](exact_solve.md).

---

## 1. Why cross the boundary at all

Forcing a continuous value into a discrete one does three things at once:

1. **It stops the gradient.** Nothing behind the cut can be rewritten by the loss.
2. **It limits what gets through.** One pick among 11 operators carries at most 3.5
   bits. Three picks carry at most 10.4, whatever the precision of the vectors on
   either side.
3. **It erases small errors.** A continuous loop adds up its drift. A value snapped
   to a symbol loses any error smaller than half the gap between symbols.

The third is why the inside of the loop can be exact, and why it stays exact on
numbers longer than any in training. The second is what would keep private weights
private. Nothing inside is private yet, since arithmetic has no secrets. The grader
in the fast weights would be the first candidate: it returns the true input minus
its prediction, so a model that knows the input can work the prediction out.

## 2. The mechanism

At every loop of the solve, each position holds a stack: the last four whole numbers
it has read within 256 bytes, latest first. Three times over:

    pick   = argmax cos(state, operator)         (discrete, from the model)
    stack  = operator(head, tail) and the rest   (exact, no weights)
    state  = state + H digits(top of the stack)  (continuous, back to the model)

After the third pick the digits on top return through a map that starts at zero.

- **Operators.** keep, drop, add, subtract, multiply, divide, remainder, power, root,
  larger, smaller. `keep` ends a chain early. `drop` skips a number that does not
  belong. One that cannot apply leaves the stack as it was.
- **Reading.** Every position parses its own prefix, so no answer can leak back from
  the text to its right. `91,385` is one number, `3, 4` is two.
- **Writing.** In the middle of writing a number, a result that starts with the
  digits already written returns the rest of them.
- **Where the 5 went.** The proposal turned a fixed symbol into an operator. Here the
  model decides at each position, because a 5 still has to mean 5 elsewhere.

## 3. How a discrete pick trains

The result has no gradient, and it needs none. In the backward pass every chain that
differs from the chosen one in a single pick is looked up, and each operator is
credited with what its result would have changed:

    d loss / d w_{step, op} = < d loss / d digits, digits of the chain with that swap >

`w` is the softmax behind the pick. This is the marginal value of changing one
decision, computed exactly for every alternative, with no sampling. The weights are
multipliers on stored results, which is where the proposal's name came from.

That credit reaches the picks through the model's own use of the digits, which at the
start means nothing. A second teacher is direct: where the text goes on to spell a
number, every swap is checked against it, and the softmax is pulled toward the
operators whose chain ends there. This is a training loss (`operators`), the only one
here, and it reaches the picks and the state behind them. The number is read ahead
for the loss alone. No pick and no returned digit depends on it.

Three things that went wrong while building it, kept here because the next operator
will meet them:

- **A spoiled chain is a trap.** At first an operator with nothing to apply to made
  the chain undefined. One pick too many then made every single swap undefined too,
  the gradient was exactly zero, and nothing could leave. Now it does nothing.
- **A sharp softmax is a trap.** With free logits every position picked the same
  operator by step 60 and the others lost their gradient. The scores are now cosines
  with a fixed scale. Sharpness never shows in the value, since the value is the
  chosen chain either way.
- **Working it out at every loop is slow.** The results depend on the numbers alone,
  so all 1,464 chains are computed once per forward for each distinct stack and the
  solve looks them up.

## 4. What to read

Omega runs the operators beside [a cache of support vectors](support_vector_cache.md),
which is what that run is about. It is worth reading even if the picks never learn.

Omega trains on odtrta's arithmetic, about 0.4% of its tokens. The run before this
one, without operators, reported 0 correct on every arithmetic task.

| Reading | What it says |
|---|---|
| Exam answers right, on and off | A fixed exam of sums, differences and products. The gap is what the operators add. |
| Exam cost of not computing | Every pick forced to `keep`. Near 0 = the model copies numbers and computes nothing. |
| Results against the text | How often the chain ends in the number the text goes on to spell, against one changed pick (reachable) and repeating the last number (copied). |
| Picks | All one operator = collapsed. All `keep` = untouched. |
| Picks still changing | Whether the solve sits on an edge between two picks. |
| odtrta's own correct rates | The same question on text the model was not built around. |

A short check on the real model (2026-12-18, about 160 steps, half the batch
arithmetic) showed the picks spreading over several operators, and results matching the
text about as often as copying did, 8% each. The exam was still at 0. That is too
short to say whether the picks learn. It cost 0.81 s a step against 0.50 without.

**What would end it.** Results that match the text no more often than copying does.
Then the picks are not learning, and the credit rule or the amount of arithmetic is
at fault. If the results match and the exam does not move, the digits are arriving
and the byte decoder is not using them.

## 5. Adding an experiment

- **An operator**: a function in `praxis/operators/table.py` from two int64 tensors to
  a result and where it is defined, then its name in a profile.
- **A profile**: an entry in `praxis/operators/__init__.py`, with its operators and
  number of steps. The table of chains grows as operators to the power of steps.
- **Something other than numbers**: a new reader beside `numbers.py` and a new way to
  return the result beside `_features`. The loop, the credit rule and the probes stay.

Candidates, none built:

- **Symbols.** Bytes fit in the integers modulo 257, where adding, subtracting,
  multiplying and dividing always give another byte-sized symbol. Upper to lower case
  is adding 32.
- **Retrieval as an operator.** Copy the word that followed this one last time.
- **Operators with private state.** A pick that asks the enclave's grader a yes or no
  question. The answer would be one bit, and the grader would stay unreadable.
- **A chosen target.** The bent line in the fast weights pulls toward the true next
  input. It could pull toward something picked instead
  ([chirp_windows.md](chirp_windows.md), Section 4a).
- **The number as an operator.** In lambda calculus 5 is "apply this five times". A
  pick that repeats the previous pick as often as the number on top.

### 5a. Selecting and editing as two operations

The idea comes from an editor where one click both selected an entry and opened it.
Two clicks fix that: one to select, one to edit. The same two things are fused here.
An operator always acts on the last two numbers read, so choosing the operator also
chooses what it acts on, and `drop` is the only way to reach past a number.

Split apart, each action has two picks:

- **Select.** Which numbers to act on, as head and tail. Selecting changes nothing,
  so a wrong selection costs nothing until an edit follows, and a second look can
  move it.
- **Edit.** Which operator to apply to the selection.

Both are discrete picks, so the credit rule in Section 3 covers them: swap one
selection, or one operator, hold the rest, and look at the digits that come out. With
four numbers there are 12 ordered pairs. Credit needs only the chains one swap away,
which is tens of chains at three actions. The table of every chain would be too
large, so the chosen chain and its swaps would be computed directly.

**A continuous number of actions.** The count is fixed at three today, and `keep`
stands in for stopping. With a length of 2.3, the digits returned would be

    0.7 * digits after 2 actions + 0.3 * digits after 3 actions

and the gradient on the length is the difference between the two, which is the
marginal value of one more action. The results stay exact and only the blend moves.
What this gives up is the limit on what gets through (Section 1): a length between
two whole numbers carries more than a pick does. While the enclave holds only
arithmetic, that costs nothing.

A length settles near a whole number only if something rewards it. A blend of two
different numbers' digits is neither number, which the loss on the text should punish
wherever the answer matters.

## 6. Every result at once (`arithmetic_shown`)

Added 2026-12-22, after the first long run of `arithmetic` (bd029efdc, 8,993 steps).

**What the picks learned.** 78% of them were `root`. The square root of a typical number
is a small number, and small numbers are what ordinary text spells most often, so the
hindsight teacher paid for a guess at the next number in the text. No exam answer was
right, with the operators or without them. What their results were worth on the exam
fell from 0.19 to 0.036 bits per answer byte.

**The change.** All 11 operators are applied to the last two numbers, and the model reads
every result at once (`praxis/operators/shown.py`):

    key_o  = E_o + K digits(o(head, tail))
    w      = softmax_o(q(state) . key_o / sqrt(d))       4 heads
    state <- state + T [sum_o w_o digits(o(head, tail))]

Nothing is picked, so there is no credit rule and no hindsight loss: the read trains by
its ordinary gradient. Whenever one operator gives the answer, it is in front of the
model. A key sees its result's digits, so a position writing a number can prefer the
results that agree with what it has written. Chains of operators are given up.

**The control.** `val_operators_exam_drawn`: each position held to one operator drawn at
random at init. The floor a choice has to clear.

**Short check** (omega's config, FineWeb alone, 200 steps): 1.7% of the step, peak
memory unchanged. With the results switched off the exam lost 0.58 bits per answer
byte, with every position held to `keep` 0.08, and with the drawn operator 0.09. The
read leaned on `multiply` (54%) and `power` (31%). No exam answer right yet.

## 7. Prior art

From memory, not searched: Neural Programmer (Neelakantan et al., 2015) picks from
built-in operations with soft weights; Neural Programmer-Interpreter (Reed and de
Freitas, 2015) learns to call programs from traces; NALU (Trask et al., 2018) puts
arithmetic into differentiable units; tool use by language models (Toolformer, 2023)
crosses the same boundary through text. The pieces here that were not found in
memory: the exact credit for every single-pick swap, and running the loop inside an
equilibrium solve.
