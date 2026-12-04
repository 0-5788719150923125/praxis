# Steering vectors: a trained conditioning input, mixed by the data's coordinates

> Status: **idea, nothing built** (2026-12-04). Read from the Mixture of Steering
> Vectors repo (MoSV) and the paper it builds on, next to Ghost Notes' Kokoro
> steering and odtrta's teacher. Continues [self_edit.md](self_edit.md), whose
> surviving kernel (a bank of stored adapters plus a router) is what MoSV turns out
> to be.

---

## 1. Where this landed

| Version of the idea | Reading | Why |
|---|---|---|
| MoSV as built: routed adapters on a frozen model | Not new here | Each "vector" is a small gated MLP of the token's hidden state, picked by a top-1 linear router. That is self_edit's test 2 with labels |
| Constant vectors in place of post-training (arXiv:2611.26627) | Real, worth a cheap check | In diffusion transformers, one constant vector per block recovers 90-96% of the RL gain with 65x fewer params than LoRA |
| Steering a model that was never trained to be steered | Weak | Mean-difference vectors recover 12-61% in that paper, and self_edit section 9 found the same: a mean direction is not a handle |
| A conditioning input trained in from the start, fed from document metadata | **The Praxis-shaped version** | Kokoro steers well because its style enters every layer and it was trained to respond to it. Praxis owns pretraining, so it can give its models the same input |
| Vectors bound to odtrta's coordinates, mixed in combinations never trained | **Strong fit** | odtrta's teacher already sums per-feature vectors and holds out combinations, and its probes measure exactly this |

---

## 2. What MoSV is, read from its code

- **The experts are adapters.** Per topic, at each steered layer (Qwen3-4B layers 9,
  18 and 27), a gated MLP: `gate` and `up` 2560 to 128, `down` 128 to 2560, `down`
  zero-initialized so a fresh expert changes nothing. Its output is added to the
  layer's MLP output. About 2.9M params per topic. "Steering vector" is loose: the
  added vector is a function of the current token's hidden state.
- **The router is a hard switch.** One bias-free linear per steered layer over the
  normed MLP input, one class per topic plus "none" (an all-zero expert), top-1 per
  token and per layer, each layer routing on its own. It is fit first on the frozen
  base with topic labels, then frozen while the experts train. Refitting it with the
  experts on gave no measurable difference.
- **The training signal is context distillation, and it is the clever part.** The
  base model answers with a topic's rules in its system prompt, and the expert is
  trained so the model gives those answers without them. No labels beyond the rules
  text, but it needs a model that already follows system-prompt rules.
- **The evaluation is a demo.** 286 held-out prompts, one Claude Haiku judgment per
  answer. The same judge family picks the training answers and scores the results,
  the test prompts were reused across runs the same day, and training data was added
  for two topics after seeing test results. The README says all three.

---

## 3. The paper underneath: post-training as a constant offset

Meral et al., *RL Post-Training in Diffusion Transformers Is Activation Steering*
(arXiv:2611.26627, Nov 2026), which MoSV credits as its inspiration. One constant
vector per block output (per guidance pass and step bin) is added to every token,
with no dependence on the input. It is fit by matching the RL-tuned model's
velocity, with no reward.

- On SD3.5-M it recovers 90.8% (PickScore), 94.4% (OCR) and 95.9% (GenEval) of the
  RL gain, with 0.29M params against 18.8M for a rank 32 LoRA.
- The mean difference between the two models' activations recovers only 61.0%,
  21.5% and 12.2%.
- The weak case is learning a new identity (DreamBooth), where LoRA wins.

Two lessons. A lot of post-training is an offset, not new function. And the offset
has to be fit by gradient: the mean difference misses most of it.

What it does not say: anything about a small model trained from scratch. RL
post-training on a large pretrained model sharpens what is already there.

---

## 4. Why Kokoro steers well

In Ghost Notes a voice is moved through its style: 256 numbers that enter every
AdaIN and AdaLayerNorm in the graph as a gain and shift per channel. The graph is
patched to take a style per token (`hosts/voice/kokoro_moving.py`). Directions are
measured off 28 readers by regression on acoustic features, in the readers' own
spread (breath on CPP, push on alpha ratio: `hosts/voice/train/kokoro_axes.py`).
Packs are mixed by weight on curves eased across the paragraph
(`hosts/voice/blend.py`).

It works because Kokoro was trained with that input. Every layer already learned to
respond to a style, so moving along one stays among voices, and moving +-2 sigma is
monotonic. A language model's residual stream has no such input. That is why
steering it after the fact is brittle, and why MoSV ended up training adapters.

Ghost also showed what kind of control sounds right: few dimensions, small steps,
eased across units, never a switch between presets. MoSV's top-1 router is a preset
switch.

---

## 5. The Praxis version: a conditioning input trained from the start

Praxis trains its own models, so it can build Kokoro's input in rather than hunting
for directions afterward.

- **The input.** A conditioning vector per token: the sum of learned per-feature
  embeddings from the document's metadata. Features: the dataset a document came
  from (every Praxis document has one, as CTRL's control codes did), and for odtrta
  documents the cell's coordinates (task, view, the framing's grammar rules,
  difficulty).
- **Where it enters.** A gain and shift on each block's norm from a small
  zero-initialized projection (Kokoro's AdaIN, DiT's adaLN-Zero), so the model starts
  exactly unconditioned. The cheaper value of the same key is the paper's: one
  additive vector per layer.
- **Dropped part of the time.** The condition is zeroed on a fixed share of
  documents, never tuned per run, so the unconditioned model is whole and is what
  plain `val_loss` measures. That also gives guidance at inference, `uncond + w *
  (cond - uncond)` (classifier-free guidance, which Sanchez et al. 2023 carried to
  language models): Kokoro's "move it 2 sigma".
- **Mixed continuously.** At inference the caller sets weights over feature vectors
  and can ease them per token, as `blend.py` does. No top-1.
- **Plumbing.** Datasets already put `doc_key` on every token, but that channel stops
  at the trainer (`scored_tokens`). The model's forward takes `block_ids` and
  `pair_ids` through the trainer's `fields` (`praxis/trainers/backpropagation.py`,
  `_handle_batch_format`); a condition channel would ride the same route. An
  odtrta cell can be rebuilt from its `doc_key`; the dataset id needs its own channel.

Existing banks (`praxis/routers/bank.py`, `praxis/routers/smear.py`, PEER) route
on the model's own state; none takes an input from outside the text.

---

## 6. odtrta: binding vectors to the data's coordinates

The teacher's learner model already does this on its own side (odtrta
`next/teacher.md`): a learned vector per task, per view and per framing rule, a
framing's vector the sum of its rules' vectors, so a framing never seen in training
(`exercise.words`, say) still gets a prediction from its parts. The stream's
held-out framings are that case: combinations whose base and format each appear in
trained framings.

- Give the model the same factorization as its conditioning. Then
  `val_odtrta/probe/framing/heldout` with the condition on is a ready-made test of
  mixing vectors in a combination never trained.
- Later, the teacher's calibrated cell vectors (its item bank across runs) can be set
  beside the model's learned feature embeddings: do the skills the teacher sees as
  one and the directions the model steers by agree? A curiosity, not a first step.
- odtrta changes nothing: the coordinates are already plain data on each document.

---

## 7. The bound

A condition is information from outside the text. With it on, a lower loss can be
nothing but that information: the model knows the task before reading it.

- **What it forbids:** reading a win off conditioned `val_loss` or conditioned exact
  match alone.
- **What it allows:** odtrta's non-plain formats state their instruction in the text,
  so on those documents the condition tells the model nothing the text does not. A
  gain there is the model computing better with the vector, not new bits. That,
  plus held-out combinations, is the honest read.

---

## 8. Tests, cheapest first

**1. Is a Praxis fine-tune an offset?** No new architecture. Copy one checkpoint and
fine-tune it briefly on odtrta arithmetic. On the frozen base, fit one constant
vector per layer by KL to the fine-tuned model's logits, and compare it with the
mean-difference vector and a LoRA of the same size, as the share of the fine-tune's
gain recovered on held-out documents. Base, tuned and fitted all come from one
checkpoint. If constant vectors recover most of it, steering is a real handle at
this scale. If they recover little, small models change function rather than
offset, and section 5 has to stand on its own.

**2. The conditioning input, one run.** `--gamma` plus one key (the input on), as
`--gamma` is `--alpha` plus one. In-run reads: odtrta probes with the condition on,
off, and shuffled (another cell's vector, the control that must hurt); held-out
framing combinations against seen ones; a guidance sweep (w at 0, 1, 2) on the
probes. **Kill it if on matches off on documents whose text states the task, and
shuffled does not hurt**: the model ignores the input. Against `--gamma`, the
dropped-condition `val_loss` says what the input costs the plain model.

**3. Steering by hand.** On that model, mix feature vectors at inference (two tasks
at half each, a format on a task it was never paired with, a weight eased across a
generation) and read the outputs, as Ghost's blends are heard. The dataset-source
vector is the one most likely to move whole generations (chat against prose).

**4. A router, only if 2 works.** For text with no metadata, a small head predicts
the feature weights from the prefix (MoSV's first step, labeled by odtrta and the
dataset ids), so the model conditions itself. It reads only what came before.

**5. MoSV itself on a foreign model.** Context distillation into a zero-init bank on
SmolLM2 through `--model-name` ([foreign_models.md](foreign_models.md)). Last: it is
self_edit test 2 with labels, and Praxis's own models cannot follow system-prompt
rules, so its training signal exists only on foreign models.

---

## To judge

- Which features go in first. The dataset source is cheap and covers every document;
  odtrta's coordinates cover only its share.
- Gain and shift on norms, or one additive vector per layer: the first is Kokoro's and
  DiT's, the second the paper's and cheaper. Both can be values of one key.
- Whether Ghost Notes' blends already are a mixture of steering vectors in the sense
  that matters: reader packs mixed by weight, measured axes, eased per token.

---

## Sources

Read:

- MoSV, https://github.com/mhndayesh/MoSV-Mixture-of-Steering-Vectors: the README,
  `mosv/train.py`, `mosv/experts_qwen3.py`, `mosv/router.py`. Not read: `mosv/model.py`,
  `mosv/build.py`, `paper/mosv.md`, the llama.cpp side.
- Meral, Oktay, Helbling, Kara, Chau, Yanardag, *RL Post-Training in Diffusion
  Transformers Is Activation Steering*, arXiv:2611.26627, through Section 4.5.
- Ghost Notes: `hosts/voice/blend.py`, `kokoro_moving.py`, `train/kokoro_axes.py`,
  `backends/kokoro.py` (headers).
- odtrta: `next/teacher.md`, `odtrta/framing.py`, `odtrta/space.py`.

Not reachable: the r/mlscaling thread (1y6hbyj).

Related, not read: CTRL (Keskar et al. 2019), FiLM (Perez et al. 2018), DiT's
adaLN-Zero (Peebles and Xie 2023), classifier-free guidance for language models
(Sanchez et al. 2023), context distillation (Askell et al. 2021; Snell, Klein and
Zhong 2022), mixtures of LoRA experts (LoRAMoE, X-LoRA, MoLE).
