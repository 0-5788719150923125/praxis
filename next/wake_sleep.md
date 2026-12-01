# Wake and sleep: an agent that acts by day and edits itself by night

> Status: **analysis, nothing built** (2026-11-28). Opened from *Self-Upgrading
> Embodied Agents* (Fan et al., arXiv:2611.31117) and the question of whether its
> loop, read next to DreamCoder, fits Praxis - with a chat room or a small
> simulated world standing in for the body. This is the same thread as
> [self_edit.md](self_edit.md) seen from a new side, and that note's bound and
> tests still apply. Short answer: the self-diagnosis does not transfer to models
> this small, the acceptance test does, and the piece Praxis is actually missing
> is the world.

---

## 1. Where this lands

| Piece | Reading | Why |
|---|---|---|
| The model reads its own weights and finds the edit | Does not transfer | In the paper it works at 27B and fails at 9B, 4B and 2B. Praxis runs at about 5M |
| Forward passes only, no gradients | No value here | It matters for a 27B model behind a serving stack. On a 5M model a backward pass costs about two forward passes |
| The night's acceptance test | **Keep this** | Paired seeds, one confirmation on tasks never used to choose the edit, withdraw by default. It caught an overfit edit in the paper, and it works for any editor |
| A world with an outcome | **Build this first** | It is the task score that `self_edit.md` section 9 ended on needing, and an exact outside reward, which `rl.md` never had |
| A chat room as the body | Only inside a world | Human chat has no outcome and cannot be replayed. Talk between agents in a scored world has both |
| Kept edits stored as a library | Open, and already specified | This is DreamCoder's shape, and it is the bank plus router that `self_edit.md` already reduced to. Its tests 2 and 3 are the tests |
| A library in the action language | Open, the closest real port | Macros chosen by description length compose exactly. Weight edits do not |

---

## 2. What the paper does

A Qwen3.5-27B agent plays ALFWorld, a text household game. Between stretches of
play ("days") it gets a "night": it replays 128 practice tasks, then has up to 20
rounds in which it can run code on its own tensors (no gradients), read its own
hidden states on recorded steps, and run paired tests of the edited weights
against the current ones on the same tasks and seeds. It then asks for one
confirmation on 256 reserved tasks and either submits the edit or withdraws. A
submitted edit becomes the agent the next night starts from. The night prompt
describes the tools and the method (diagnose first, treat anything within two
standard errors as noise) and names no cause, layer, direction or strength.

What happened over four nights:

- **One edit was kept, on night 2.** The agent noticed that many of its replies
  ran into the 512-token cap before giving an action. It took the difference of
  mean hidden states at the last layer between 32 concise steps and 32 cut-off
  steps, and wrote that direction into the attention output projection of layer
  16 as `W <- W + 10 u u^T W`. It got there by trial: layer 63 first, then a
  layer 48 MLP, then layer 16 with the wrong sign.
- **Held-out result, 48 paired seeds per task:** tasks completed 41.6% to 45.2%
  (+3.6 points, 95% interval +1.9 to +5.2), steps with no action 45.9% to 39.5%,
  tokens per episode 15.1k to 13.9k. The gain is larger in unseen rooms (+4.4)
  than in seen ones (+2.7).
- **Nights 1, 3 and 4 withdrew.** Night 3 ran fourteen paired tests on top of the
  kept edit and none was clearly better. Night 4 looked good on practice tasks and
  showed no gain on the reserved ones, which the agent itself called overfitting.
- **Scale:** the 2B model completes too few tasks to measure anything. The 4B
  model's edits made things worse and it withdrew. The 9B model edited itself
  without ever asking for a test and failed confirmation. Only 27B diagnosed,
  measured and kept.
- **Cost:** 7.7 hours on one GPU for the night that kept its edit.

What it does not show:

- **No trivial baseline.** The failure is replies cut at a token cap. Nothing in
  the paper raises the cap, adds a "be concise" line, changes the temperature, or
  applies the same direction as a steering vector at inference.
- **No gradient baseline.** No fine-tuning or LoRA on the agent's own successful
  episodes, and no RL run. The case against training is argued, not measured.
- **No compounding.** "Multi-round" means the kept edit survived two more nights
  and nothing collapsed. No second edit was ever stacked on the first.
- **A side effect the agent reported itself:** fewer malformed actions, more
  repetitive play.
- **No code, no limitations section, one environment, one model family.**

"Embodied" here means a text game. There is no robot and no physics. Observations
are text, actions are one admissible command per step, and the only outside signal
is whether the task was completed.

---

## 3. This is the self-edit thread again

The paper is the weight-space programming setup from `self_edit.md` section 2 with
the outside editor replaced by the model itself. It lands on the same obstacle
class: that post's headline case was Qwen3.5-0.8B with token-limit hits falling
from 93 to 33.1, and this one is replies cut at a cap.

**The bound from `self_edit.md` section 3 holds, and the paper is a clean example
of it.** The direction `u` is computed from the model's own activations, and its
two classes (concise, cut off) are properties of the reply, visible without the
environment. The world contributes only the accept or withdraw decision: a few
bits per night, one kept edit in four. So the agent learned nothing about
ALFWorld. It removed an obstacle. The larger gain in unseen rooms fits that
reading, since a formatting fix should not care which rooms it has seen.

**The scale result agrees with the argument that note could only make by hand:**
"a model has no spare capacity to hold a description of the object it is made of."
Here that is measured. Below 27B the diagnosis fails in three different ways.

So "a Praxis model upgrades itself by reasoning about its weights" is out. The
question that survives is narrower: **given a world that scores outcomes, what
is the cheapest editor that gets edits past the paper's acceptance test, and does
anything beat a plain gradient step?**

---

## 4. Next to DreamCoder

DreamCoder (Ellis et al., 2020) alternates three phases:

| DreamCoder | What it does | In the paper | At Praxis scale |
|---|---|---|---|
| Wake | Solve tasks by search, guided by a recognition model, using the current library | The day | Play episodes in a world |
| Abstraction sleep | Refactor solved programs, add the fragments that shorten library plus solutions | Missing. An edit is merged into the weights and nothing is stored | A bank of kept edits, or macros in the action language (section 6, steps 4 and 5) |
| Dream sleep | Train the recognition model on replays and on fantasies sampled from the library | Half: the night replays practice episodes, but trains nothing | Train the router on replays and on episodes the world generates |

The paper has the day and night rhythm and none of the content. No library grows,
nothing is compressed, and it does not cite DreamCoder or wake-sleep at all (it
cites Voyager, as a skill library that costs tokens every step).

Two things DreamCoder has that weight edits lack:

- **Exact composition.** A library function called inside another function still
  means what it meant. Two rank-one edits to the same residual stream interfere,
  and `exact_solve.md` already found that summing rank-one experts collapses to
  one nonlinear feature. A bank of edits has to select, never sum.
- **A compression objective.** DreamCoder accepts an abstraction when it shortens
  the total description. The paper accepts an edit when a paired test passes. The
  second is the right gate for behavior, and the first is the right gate for a
  library. A Praxis version wants both: an entry joins the bank when it passes
  the test, and the bank shrinks when a smaller one still passes.

And one thing the paper has that DreamCoder lacks: an honest held-out test of
every change, including the choice to make no change.

The connection worth keeping: "DreamCoder for weights" is a library of edits plus
a recognition model that picks among them. That is the bank of adapters plus a
router that `self_edit.md` arrived at from measurements. What this thread adds is
a source for the bank's contents that needs no domain labels - the world's
outcomes - and a rule for when an entry is allowed in.

---

## 5. What counts as a body

The method needs four things from a body, and nothing else:

1. **An outcome computed outside the model.** Task done, or steps survived.
2. **Replay.** The same task and seed run again with different weights, so two
   versions of the agent can be compared pair by pair.
3. **A score off the floor and off the ceiling.** The 2B model failed on the
   floor. An edit that helps cannot be seen at 2% or at 98%.
4. **Cheap episodes.** The paper's own first attempt with 8 seeds per task was
   almost all noise, and it needed 48.

**A chat room with people fails 1 and 2.** There is no outcome and no replay.
`rl.md` and `homeostatic_engagement.md` already cover what happens when
engagement stands in for an outcome, and how little signal a person supplies. A
chat room works as a body only as a channel inside a world that scores what the
talk leads to: agents that have to tell each other where the food is.

**A small simulated world passes all four, if it is deterministic.** The Sims and
Pokemon framings each supply something specific:

- **Needs** (energy falls, food restores it) give survival time as an outcome
  with no reward designer's taste in it.
- **Fights** give a direct paired comparison: tonight's self against last
  night's self, in the same world, on the same seed. The paper's baseline is
  already "last night's self." The opponent has to be frozen for the test, since
  a paired test against an opponent that also changed measures nothing.

**The model has to be taught to act, since a 5M model follows no instructions.**
The world writes episodes as plain transcripts, scripted players of graded skill
generate them, and they join the training mix like any other dataset
(`praxis/data/datasets/synthetic.py` and `git_history.py` are the pattern). Acting
is then next-byte prediction:

```
@ energy 7 | food north 2 | wolf east 3
> move north
@ energy 6 | food north 1 | wolf east 3
> move north
@ energy 5 | on food
> eat
```

An unparseable action is "nothing happens," as in the paper. The same transcripts
train next-observation prediction, which is the smallest honest piece of
`world_models.md`.

**Ghost Notes is the viewer, not the simulator.** A night needs thousands of
seeded, replayable episodes, and Godot physics in that loop would be slow and
would compete with training for the GPU. The world belongs in a small headless
Python module that records episodes as data. Ghost Notes already treats shows as
data and has `Swarm` fields with predator-prey on its roadmap, so it can play
recorded episodes back. So can the Arena card in the dashboard
(`praxis/web/src/js/arena.js`), whose voter pool is commented as the slot a
generative process will one day drive.

Naming trap: `praxis/environments` already means launch environments (`dev.yml`).
The world needs another name.

---

## 6. Approaches, cheapest first

**0. A world sized to the model.** A seeded grid with needs and four or five
verbs, transcripts as above, scripted players, a dataset entry, and an evaluation
that runs the model as the player and reports completion and survival by seed.
One fork of the current byte-latent run with the transcripts in its mix, and the
world score read in-run. No new dependency. BabyAI is the published alternative
(it has an expert bot) at the cost of `minigrid` and `gymnasium`, worth it only
if comparison with the literature matters. **Kill it if no difficulty tier puts
the trained model between 20% and 80%.** Below that there is nothing for a night
to measure. This step pays off even if every later step fails, because it is a
task score a tiny model can move.

**1. The gate, with a gradient as the editor.** A night is: fine-tune a copy on
the day's successful episodes, run the paired test on practice seeds, confirm
once on reserved seeds, keep or withdraw. This is filtered behavior cloning
behind the paper's acceptance rule, the same shape SEAL uses, and it is the
baseline every other editor has to beat. Three reads, all inside one run: the
share of nights kept, whether the score compounds across kept nights (the paper
never showed this), and whether earlier tiers hold. The last one is the
sequential protocol `continual_learning.md` said Praxis does not run, with a
guard against forgetting built in: an edit that breaks an old tier fails
confirmation. **Kill it if kept nights do not compound past the first.**

**2. Obstacle edits by search.** The paper's edit with no reasoner behind it. For
each layer, take the difference of mean hidden states between steps that ended in
a valid action and steps that did not, write `W <- W - a u u^T W` at each layer in
both signs at a few strengths, and send every candidate through the gate. The
paper's agent needed exactly this trial and error over layer and sign. Controls
from `self_edit.md` section 9: a random direction and a sampler temperature
change, plus step 1's gradient night at an equal budget of forward passes. **Kill
it if no direction beats both the sampler and the gradient night on reserved
seeds.** Expect that outcome: on `gpt2-1` the one real direction was matched by a
hotter sampler.

**3. Claude as the night editor.** `self_edit.md` test 4 with a protocol and a
score: the same three tools (code on tensors, read hidden states, paired test),
20 rounds, one confirmation, run through the CLI. This is weight-space
programming, not self-upgrading, and the likely payoff is diagnostic - a readable
account of what a tiny model does wrong in the world. Worth running only after
step 2 shows whether there is any obstacle to remove.

**4. Kept edits as a library.** Store each kept edit as a bank entry and do not
merge it. A router reads the first bytes of an episode and selects one. Two more
kinds of night follow DreamCoder: an abstraction night replaces two entries with
one when the reserved score holds, and a dream night trains the router on replays
plus fresh episodes from the world, which stands in for DreamCoder's fantasies.
This inherits `self_edit.md` tests 2 and 3 unchanged, including the
matched-parameter test against a plain larger model, and the prismatic8 warning
that low-rank deviations shed dimensions. It needs a world with distinct regimes
(biomes, task families). In a uniform world one adapter fit on everything already
takes most of the gain.

**5. A library in the action language.** The closer port of DreamCoder. Find
action sequences that recur in successful episodes, keep the ones that shorten
the total transcript length, give each a name, and let the world expand the name
when the model emits it. Rewrite the transcripts with the names and train on
them. Unlike a weight edit, a macro composes exactly, can be read, and saves
bytes per decision, which is real compute for a byte model. One read costs
nothing: whether macro boundaries fall where a byte-latent patcher already puts
its patch boundaries ([symbolic_chunks.md](symbolic_chunks.md) is the same
trade). **Kill it if macro transcripts do not raise the reserved score per
generated byte at equal training.** Prior art to read first: Stitch and LILO for
the compression step, and Jiang et al.'s options-by-compression work for the
agent setting.

**Later: several agents in one world.** Copies carrying different kept edits
share a world, the gate becomes selection, and a `say` verb whose text appears in
the others' observations is the chat room with an outcome attached. It adds a
moving opponent to every measurement, so it waits for step 1 to work with one
agent.

Steps 0 and 1 are the recommendation. Everything after them depends on what step
1 reads.

---

## 6b. First result (2026-11-29)

Step 2 was run on a small loop that has a task score, in
[figure_eight.md](figure_eight.md) section 8 (`tools/probe_night_toy.py edit`).
A plain weight-tied loop trained on prefix sums often falls apart when run for
more laps than it trained with. The night found the direction its state drifts
in, removed it from one weight with no gradient, chose the weight and strength
on practice strings, and confirmed on fresh ones. Of six loops, three edits were
kept, and two of those took the loop from solving 26% and 7% of strings four
times the training length to 99% and 95%. One edit that helped the tested length
cut the longer strings from 0.93 to 0.20 and was withdrawn only because its gain
was small: the night has to test what matters.

At scale (36 loops, up to three nights, the night testing strings four times the
training length): 4 loops solve before any night, 14 after one, 15 after three.
A random direction in place of the drift passes the keep-or-withdraw test just as
often and leaves 6 solving, so the test is easy to pass and the direction is what
matters. Later nights compound a little: eight more edits kept, one more loop
solved. No loop whose training had stalled was repaired.

So an obstacle edit by search works at 19,000 weights when there is a score to
test against. It removed an obstacle and added nothing, as section 3 says it
must. The gate over backprop (step 1) was also run and was mixed: it helped
three of six seeds, hurt two, and withdrew a third to most of its nights.

**A night test that needs no answers** (`tools/probe_ensemble_toy.py`, same
day). On the same loops, a loop that has the procedure gives the same answers
when its laps are doubled, and one that only fitted the training length does
not. Across 36 loops in three designs the most settled loop always solved, and
by a third of the way through training this reading sorted 24 loops as well as
the answers did. Keeping a loop only if it is settled, and restarting otherwise,
took one design from two solving seeds in three to 12 trials of 12. So for a
model that loops, "does more thinking change the answer" can stand in for a
scored world when choosing between candidates. It cannot tell a right answer
from a settled wrong one, and it says nothing for a model that does not loop.

---

## 7. What not to build

- **Self-diagnosis by the small model.** The paper measured where that ability
  starts, and it is more than three orders of magnitude above these models.
- **Human chat as the reward.** No outcome, no replay, and `rl.md` is the record.
- **Godot in the training loop.** Viewer only.
- **A forward-only rule.** It solves a problem a 5M model does not have.
- **Merging kept edits by summing them.** Select from a bank.

---

## 8. Caveats

- The paper was read through a fetch agent in chunks. One stretch of about 20,000
  characters (the end of Appendix D and the Appendix E figure captions) was seen
  only as a summary. Which token positions were pooled to compute `u` was not
  found. The PDF did not yield text.
- DreamCoder is described from memory and was not re-read for this note.
- Nothing here was measured. Every claim about Praxis is an argument from
  `self_edit.md`'s numbers on one frozen checkpoint.
- The paper is one preprint, a week old, with no code and no replication.

---

## Sources

Read (with the gap above):

- Fan et al., *Self-Upgrading Embodied Agents*, arXiv:2611.31117v1 (Nov 2026)

From memory, ID given by the user:

- Ellis et al., *DreamCoder*, arXiv:2006.08381

IDs confirmed, not read in full:

- Wang et al., *Voyager*, arXiv:2305.16291
- Bowers et al., *Top-Down Synthesis for Library Learning* (Stitch), arXiv:2211.16605
- Grand et al., *LILO*, arXiv:2310.19791
- Shridhar et al., *ALFWorld*, arXiv:2010.03768
- Chevalier-Boisvert et al., *BabyAI*, arXiv:1810.08272

Named, not fetched:

- Fan et al., *Language models can rewrite their own weights*, arXiv:2611.21885 (the same group's earlier result, on math)
- Jiang et al., *Learning Options via Compression*, NeurIPS 2022 (ID not confirmed)
