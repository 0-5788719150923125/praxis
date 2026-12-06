# Perpetual inference: a fixed rolling cache that thinks to keep what it evicts

> Status: **toy Tests 0 to 0f and 1 run; scoreboard at the top of section 9**
> (2026-12-05). Opened from *WhiteMatter:
> All-to-All Cross-Layer Connections via KV Source Mixing* (Zhang and Ren,
> [arXiv:2608.18486](https://arxiv.org/abs/2608.18486), code at
> [Cy-47/White-Matter](https://github.com/Cy-47/White-Matter)) and from a real
> problem: large models stop before long tasks are done, and need a human to
> start them again. Siblings: [declarative_insertion.md](declarative_insertion.md)
> (why a discrete thought gets no gradient), [wake_sleep.md](wake_sleep.md) and
> [figure_eight.md](figure_eight.md) (a label-free test for loops),
> [predictive_memory.md](predictive_memory.md) and the Titans thread (the model
> switched its memory off when nothing needed it), [ouroboros.md](ouroboros.md)
> (halting), [generation_cache.md](generation_cache.md) (the cache we have).
>
> Short answer: there is something here, but the part that decides it is not the
> part that first looks new. Thought steps that only write K/V can carry a fact
> through eviction only if the fact has a way back **down** the layer stack. A
> plain transformer has almost none. WhiteMatter is exactly a way back down,
> which is why the two ideas belong together.
>
> The toy agrees (section 9). Without a way down, recall dies at a gap of exactly
> `N x W` tokens, at every depth tried, and a fixed think token buys nothing over
> plain filler. With continuous thoughts or depth-mixed K/V, recall is flat to
> `16 x W`, twice the longest gap seen in training, and continuous thoughts hold
> a fact through 256 idle steps with no input and no drift.
>
> Two eviction variants changed the picture. Resampling the window instead of
> cutting it (stretch) reaches 2.3x the plain window, but only out to the gaps it
> trained on. A learned keep score that merges low-value entries into neighbors
> (merge) recalls perfectly at every gap: it learned to keep the four entries that
> hold the answer and drop the rest. Vanilla attention, trained longer, also
> recalls perfectly, so merge matches the ceiling rather than beating it, with 16
> slots instead of a growing cache. That toy was the easy case for it, and two
> harder ones took the win back (Tests 0c and 0d). With more facts than slots,
> merge keeps about one fact per slot and loses the rest. When a later cue says
> which facts will be asked, merge ignores it. Merge is learned eviction, which is
> known (DMC, TOVA, Neural Garbage Collection): keep it as the eviction baseline,
> not as a direction. Summing instead of averaging did not help either: given the
> choice, the model evicted (Test 0e). What still stands is the way back down:
> continuous thoughts and depth-mixed K/V.

---

## 1. Where this lands

| Piece | Reading | Why |
|---|---|---|
| Inference that never ends, constant-size state | Real, and it makes this a recurrent model | A window of `W` entries updated by append-and-evict is a recurrent state of `W x N x 2 x d_kv` numbers. The transition is a forward pass. The right baselines are recurrent ones (sliding window, the Gated DeltaNet hybrid) |
| Thought steps whose only product is K/V | **Keep, as continuous thoughts** | With a discrete or fixed think token, a relayed fact can only climb layers, and it leaves through the top after about `N` relays (section 3) |
| Evict from the front, oldest first | **Reconsider** | The compression pressure, with no policy to learn. But in the toy a learned keep score that merges low-value entries into neighbors beat it at every gap (section 9). Untested where importance is only known later |
| Compression pressure "for free" | Only if the data and the gradient supply it | Next-token loss on dependencies longer than `W`, with gradients through the thought steps. When the Titans memory got a gradient path and had no need, the model turned it off (section 5) |
| Fast path and slow path | Keep, knowing the slow rate is a forgetting rate | Under oldest-first eviction, every idle thought pushes out an entry. Idle thinking has to be worth more than what it evicts, and the model needs a "don't think" option |
| No document boundaries | Free at inference; training needs carried state | `row_continues` and stitched rows from the Titans thread already carry state across batch rows |
| Fixes agents that stop early | Partly: it makes stopping reversible, it does not remove it | Section 7 |

---

## 2. The proposal, restated precisely

State: a window of `W` entries at every layer, plus one sink that is never evicted
(section 6). Two kinds of step, each one forward pass over the window:

- **Input step.** An arriving token (user text, tool output, or a token the model
  itself emits) attends to the window, appends its K/V at every layer, and the
  oldest entry is evicted.
- **Thought step.** The same, except the input is not a token the model shows
  anyone, and nothing is emitted. The only lasting effect is the new K/V entry
  and the eviction.

Clock: input steps run as fast as input arrives (fast path). Thought steps run
interleaved with input when busy and on a slow timer when idle (slow path). The
window is never reset, so there is one stream and no documents.

The hope: since the window is the whole memory and the front keeps falling off,
the model is pushed to write thoughts that hold more than the entries they
replace. Compression becomes the only way to keep anything.

---

## 3. The part that decides it: information can only climb

In a decoder, entry `t`'s key and value at layer `l` are computed from `t`'s
residual stream as it enters layer `l`. Two facts follow:

1. **Layer 1 K/V depends only on the input embedding.** For a fixed `<think>`
   embedding it is a constant (up to position). Nothing about the context gets in.
2. **A new entry reads entry A's layer-`l` K/V only through its own layer-`l`
   attention**, and what it reads lands in its residual *after* layer `l`. So it
   can appear in the new entry's K/V at layers `l+1` through `N` and nowhere lower.

So each relay, from an entry about to be evicted into a new thought entry, moves
the fact up at least one layer. After about `N` relays it is above the top layer
and gone. One relay can span up to `W` positions, so a fact survives at most about
`N x W` steps of stream. This is the effective-context limit of Transformer-XL
(Dai et al. 2019), and it is why the Feedback Transformer (Fan et al. 2020) exists.

What this rules out, and what it does not:

- **Ruled out:** a K/V-only relay keeping a fact longer than about `N x W` steps,
  however well it is trained. At `N = 4`, `W = 256` that is about 1,000 steps. A
  model that "runs forever" with a 1,000-step horizon is a sliding window with
  some extra reach.
- **Not ruled out:** anything inside `N x W`, and keeping a fact indefinitely
  through any channel that goes back down. In a plain transformer the only
  downward channel is the next entry's input embedding. A sampled discrete thought
  token carries at most `log2(V)` bits per step down that channel (about 17 bits
  at a 151k vocabulary, 8 bits at bytes). A fixed think token carries zero.

The irony is that the text the proposal throws away is the only thing that goes
back down. Throwing away the text is fine. Throwing away the downward channel is
not. Three ways to have one:

| Downward channel | Width per step | Cost | Prior art |
|---|---|---|---|
| Sampled discrete thought token | at most `log2 V` bits | A discrete choice gets no gradient: it needs REINFORCE, a filter, or gold thoughts ([declarative_insertion.md](declarative_insertion.md)) | Quiet-STaR, Thinking States |
| **Continuous thought**: the top hidden state, projected, becomes the next step's input embedding | `d` numbers | Thought steps are sequential in training (they are sequential at inference anyway) | Coconut |
| **Cross-layer K/V**: every layer reads a mixture of all depths of past entries | full, and for input entries too | WhiteMatter's training is 2.3x the FLOPs and its prefill runs at 31% of vanilla throughput | Feedback Transformer, WhiteMatter |

Recommendation: continuous thought first, because it is literally a thought that
produces no discrete output and it costs nothing we were not already paying.
Depth-mixed K/V second. They compose.

---

## 4. WhiteMatter, and why it fits this better than its own setting

**What it is.** At each token, the inputs to all `L` layers are RMS-normalized and
mixed across depth into `k` channels, with separate routers for keys and values.
The router weights are signed, input-dependent (a linear map from every second
layer's state), and not a softmax; RMSNorm after the mix handles scale. Each
channel gets its own K and V projection, and layer `l` reads channel `l mod k`.
The channels for token `i` are built after token `i`'s whole stack runs, so later
tokens read them and token `i` itself does not. The cache holds `k` channels per
token instead of `L` layers.

**What it measured.** Trained from scratch on FineWeb-Edu at 2048 tokens. At
`D = 512`, 16 layers: perplexity 49.34 (vanilla) to 43.28 (full cache, `k = 16`)
and 44.40 (half cache, `k = 8`), both below a 24-layer vanilla model (44.71). At
1.3B, half cache: 26.61 to 24.67, with 39% less decode memory. Removing the
deep-to-shallow reads (layer `l` restricted to sources `0..l`) costs 4.1%
perplexity. Static routing instead of input-dependent costs 1.9 to 3.0%. Training
needs fixed-point passes (one without gradient, two with), because a shallow layer
now depends on a deep layer of the previous token.

**Why it fits a rolling window.** In a rolling window the cache is the model's
entire state, so three of its properties matter more here than in the paper:

1. **The state is closed under relay.** A shallow layer of a new entry reads the
   deep state of an old one, so a relayed fact does not climb out of the top.
   Section 3's limit does not apply. The 4.1% their ablation measured is for
   2048-token documents with nothing evicted; in a window where everything old
   must be relayed or lost, the same ablation should cost far more. That is a
   prediction, and Test 0 checks it.
2. **Half the bytes per entry.** At a fixed memory budget, `k = L/2` doubles `W`.
3. **Their main cost is partly one we pay anyway.** Thought steps are sequential
   regardless. Input chunks would inherit their fixed-point passes, though, which
   plain continuous thought does not need. That is the reason to try continuous
   thought first.

**What they did not test:** long context, streaming, eviction, or any recurrence.
Their longest run is 4096 tokens on an 8-layer model, used only to check
convergence. Keys are stored after RoPE, which a rolling window cannot use as is
(section 6). The repo is MIT-licensed and includes the cyclic kernel and a
Feedback Transformer baseline.

---

## 5. Where the compression pressure comes from

Next-token loss supplies it, but only when both of these hold:

1. **The data has dependencies longer than `W`.** Otherwise the window already
   holds everything the loss asks for, and thoughts are dead weight.
2. **The gradient reaches the thought steps.** Truncated backprop through the
   relays, across several chunks.

If either fails, the model learns to ignore its thoughts. Praxis has measured this
once already: in the Titans thread, run `-d` gave the memory a real gradient path,
and the model drove `memory_write` down five orders of magnitude, from 1.2e-1 to
about 1e-7, because nothing at that span needed it. The fix is to make need
constant: keep `W` small next to the data (64 to 256 entries) so that relaying is
the normal case, not a rare one.

The training loop, as plainly as possible:

```
window = [sink]                      # carried across rows via row_continues
for chunk in stream (C tokens each), G chunks per backward:
    logits = forward(chunk, attending to window)   # parallel over C, causal
    loss += next_token_loss(logits, chunk)
    window.append(kv(chunk))
    for k in range(K):                             # sequential
        h = forward(thought_input(previous_top_state), attending to window)
        window.append(kv(h))
    window.evict_oldest_to(W)
backward(loss); window = detach(window)
```

Evicting per chunk instead of per token is an approximation that tightens as `C`
shrinks.

**How many thoughts.** A fixed `K` per chunk is fine for the first test and should
not survive it. Two automatic options, no per-run knob:

- **Eviction pressure.** Measure the attention mass the current step puts on the
  entries next in line for eviction. If the model is still reading what is about to
  fall off, think before evicting. No parameters.
- **Halting.** Hard-concrete or KL halting from [ouroboros.md](ouroboros.md), with
  "no thought" as a real option.

**Reconstruction loss** (ICAE, AutoCompressors) is the fallback if plain LM loss
does not create pressure. Keep it out of the first test: it trains "remember
everything", which is not the same as "remember what the future needs".

---

## 6. Mechanics that break if ignored

- **Sinks.** Oldest-first eviction eventually removes every sink, and StreamingLLM
  showed that evicting the first tokens collapses a model trained with them. Praxis
  already has a sink that cannot be evicted: `ghostmax`
  (`praxis/attention/core.py`), an implicit zero logit present at every step. Use
  it. See [information_density.md](information_density.md).
- **Positions.** Absolute RoPE positions grow without bound. Use positions relative
  to the window slot (StreamingLLM re-rotates at read time, so keys are stored
  unrotated), or ALiBi, or no positions. The upside: no distance at inference ever
  exceeds `W`, so there is no length-extrapolation problem at all. Every distance
  the model sees forever was seen in training.
- **Entry types.** Let the model tell thoughts from inputs. With continuous thought
  this comes free, since a thought's input is a projected hidden state, not a
  token embedding.
- **Idle drift.** Running a map forever with no input can settle to a fixed point
  or oscillate, and the window then fills with copies of one thought. The test for
  this already exists: wake_sleep.md 6b's label-free check, "does the answer change
  when the laps are doubled", becomes "does recall change when the idle steps are
  doubled".
- **The cache we have.** `PraxisCache` and `cache_refusal()` assume a cache that
  only grows. `--window-size` exists, but as a mask in `self_attention.py`, not an
  evicting cache. Byte-latent runs the trunk once per closed patch
  ([generation_cache.md](generation_cache.md)), so a thought there would be one
  patch-level step. Do the toy on a plain small transformer first.

---

## 7. What it does and does not do for agents that stop early

Stopping is a learned action. The end-of-turn token has a learned probability.
Training episodes end, and their reward usually arrives at the end. The context
fills, and a model trained on finite episodes wraps up as it fills.

Perpetual inference removes two of those mechanically: the context never fills
(the state is constant), and nothing is terminal (end-of-turn becomes "go idle").
It does **not** remove the decision. "Go idle" is the same choice under a new
name, and if training rewarded finishing quickly, the model goes idle early
instead of stopping early.

What does change is that **stopping becomes reversible**. A slow-path thought can
wake the fast path ("I wasn't done"). Today, after end-of-turn, nothing happens
until a human types, which is exactly the problem described. That is the real
value for this goal, and it can be tested now without new architecture: a harness
loop that re-prompts a model when it stops while work remains. If reversible
stopping does not help there, this architecture will not fix it either. If it does
help, perpetual inference is the version that does not pay to re-read a growing
transcript every time.

For training the idle-or-continue choice, the model needs a cost on idling while
work remains, which means an outside signal of pending work: the scored world that
[wake_sleep.md](wake_sleep.md) step 0 already asks for.

---

## 8. Prior art, closest first

Searched 2026-12-05, not exhaustive. Each piece exists. I did not find the whole:
oldest-first eviction as the only memory rule, thought steps as the only
compressor, idle thinking on a slow clock, and one stream that is never reset.

**Closest wholes**

- **MemoryLLM** (Wang et al. 2024, [arXiv:2402.04624](https://arxiv.org/abs/2402.04624)).
  A fixed pool of latent memory tokens at every layer. Each update computes `K` new
  memory tokens from the last `K` and the new text, then drops `K` random old ones.
  This is nearly the literal "rolling, churning, fixed state". It updates only on
  new text (no idle thought), drops at random rather than oldest-first, and loses
  knowledge past about 20k tokens. **M+** ([arXiv:2502.00592](https://arxiv.org/abs/2502.00592))
  keeps dropped tokens in a retrievable store on the CPU and reaches 160k.
- **AbridgeKV** (Cai et al., Oct 2026, [arXiv:2610.20641](https://arxiv.org/abs/2610.20641)).
  When a 512-token block of generated text finishes, learned pause tokens run once,
  their K/V becomes the block's summary, and the block's own K/V is freed. Trained
  with plain next-token loss and no teacher (distillation did not help). At
  Qwen3-4B on competition math: 43.0 vs 43.8 with a 3.5x smaller cache. This is
  measured evidence that LM loss alone can teach a model to compress into
  thought-token K/V. The cache still grows (a quarter of the history), there is no
  downward path, and no idle thought.
- **Fast-slow latent recurrence** (Takashiro et al. 2026, [arXiv:2604.01577](https://arxiv.org/abs/2604.01577)).
  A fixed latent carried across an unbounded stream, never reset, with several
  inner updates between observations: the fast and slow clock. Trained on lengths
  up to 40, Dyck accuracy holds near 80% to length 10^5. The latent is a separate
  state, not a K/V window.
- **Thinking States** (Amos et al., Feb 2026, [arXiv:2602.08332](https://arxiv.org/abs/2602.08332)).
  Thoughts decoded from a deep layer are compressed and added to the next chunk's
  input embeddings: an explicit downward path. Supervised on gold thoughts with no
  backprop through time; no idle thinking.

**Memory across segments**

- Transformer-XL (Dai et al. 2019, [arXiv:1901.02860](https://arxiv.org/abs/1901.02860)): the `N x W` limit.
- Compressive Transformer (Rae et al. 2019, [arXiv:1911.05507](https://arxiv.org/abs/1911.05507)): old memories compressed by a fixed function instead of dropped.
- Feedback Transformer (Fan et al. 2020, [arXiv:2002.09402](https://arxiv.org/abs/2002.09402)): all layers read a memory built from all layers; sequential in time.
- Recurrent Memory Transformer (Bulatov et al. 2022, [arXiv:2207.06881](https://arxiv.org/abs/2207.06881)): memory tokens carried between segments.
- Block-Recurrent Transformer (Hutchins et al. 2022, [arXiv:2203.07852](https://arxiv.org/abs/2203.07852)).
- TransformerFAM (Hwang et al. 2024, [arXiv:2404.09173](https://arxiv.org/abs/2404.09173)): feedback activations as working memory over a block sliding window.
- Activation Beacon (Zhang et al. 2024, [arXiv:2401.03462](https://arxiv.org/abs/2401.03462)): per-chunk beacon K/V kept, raw K/V dropped.
- Gist tokens (Mu et al. 2023, [arXiv:2304.08467](https://arxiv.org/abs/2304.08467)): a prompt compressed into a few tokens' K/V.

**Eviction**

- StreamingLLM (Xiao et al. 2023, [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)): a rolling window plus sinks, unbounded, no compression. This is the floor.
- Neural Garbage Collection (Li et al., Apr 2026, [arXiv:2604.18002](https://arxiv.org/abs/2604.18002)): the model learns which K/V to evict, by RL from outcome reward. The learned alternative to oldest-first.
- Dynamic Memory Compression (Nawrot et al. 2024, [arXiv:2403.09636](https://arxiv.org/abs/2403.09636)): learned merging of cache entries in place.

**Compute with no output**

- Pause tokens (Goyal et al. 2023, [arXiv:2310.02226](https://arxiv.org/abs/2310.02226)): gains needed pretraining with the tokens.
- Coconut (Hao et al. 2024, [arXiv:2412.06769](https://arxiv.org/abs/2412.06769)): the continuous-thought channel recommended in section 3.
- Quiet-STaR (Zelikman et al. 2024, [arXiv:2403.09629](https://arxiv.org/abs/2403.09629)).
- State Stream Transformer V2 (Aviss 2026, [arXiv:2605.00206](https://arxiv.org/abs/2605.00206)): a persistent per-layer state and repeated passes per token.

**Idle compute**

- Sleep-time compute (Lin et al. 2025, [arXiv:2504.13171](https://arxiv.org/abs/2504.13171)): thinking about a context before the question arrives, done in text. About 5x less test-time compute at equal accuracy.
- Continuous Thought Machines (Darlow et al. 2025, [arXiv:2505.05522](https://arxiv.org/abs/2505.05522)): an internal clock decoupled from the input.

**Cache sharing across layers**

- WhiteMatter (section 4); LCKV (Wu and Tu 2024, [arXiv:2405.10637](https://arxiv.org/abs/2405.10637)), which WhiteMatter compares against.

**Recurrent baselines already in Praxis**

- Gated DeltaNet (Yang et al. 2024, [arXiv:2412.06464](https://arxiv.org/abs/2412.06464)), `--gdn`.
- Titans (Behrouz et al. 2024, [arXiv:2501.00663](https://arxiv.org/abs/2501.00663)), `praxis/memory/`.

---

## 9. Tests, cheapest first

### Scoreboard: every arm against the plain window and vanilla attention

Two references. The floor is a sliding window that evicts the oldest entry, with
no thoughts. The ceiling is vanilla causal attention: nothing is evicted, so its
cache grows with the stream (280 entries at a gap of 256, against 16 slots for
every other arm). Same toy for every arm: `N = 4`, `d = 128`, `W = 16`,
`C = 8`, four key-value pairs then a gap of filler, trained 1,500 steps on gaps
from 0 to 128 (`8W`), one seed, chance 0.06. All rows but the fixed think token
come from one run (`perpetual_matrix.log`); the fixed think token is from
`perpetual_arms.log` and vanilla attention from `perpetual_full.log`, same
config and seed.

Recall by gap, in tokens. **Bold**: at chance. The training range ends at 128.

| Arm | What changes | 0 | 32 | 64 | 96 | 128 | 192 | 256 | Recalls to | vs window |
|---|---|---|---|---|---|---|---|---|---|---|
| **vanilla attention (ceiling)** | nothing evicted; cache grows with the stream | 0.58 | 0.61 | 0.60 | 0.60 | 0.59 | 0.57 | 0.54 | 256+ | 4.6x+ |
| **window (floor)** | nothing | 0.48 | 0.52 | **0.06** | **0.07** | **0.06** | **0.06** | **0.06** | 56 | 1x |
| fixed think token | + 2 thoughts per chunk, fixed input | 0.55 | 0.56 | **0.06** | **0.05** | **0.07** | **0.07** | **0.07** | 48 | same |
| stretch | resample the window instead of cutting | 0.56 | 0.58 | 0.56 | 0.56 | 0.55 | 0.29 | **0.07** | 128 | 2.3x |
| anchor | stretch, first entry pinned | 0.55 | 0.55 | 0.57 | 0.56 | 0.55 | 0.13 | **0.06** | 128 | 2.3x |
| depth-mixed K/V | old entries offer deep layers to shallow ones | 0.55 | 0.58 | 0.55 | 0.56 | 0.57 | 0.55 | 0.54 | 256+ | 4.6x+ |
| continuous thoughts | + 2 thoughts per chunk, input is the last top state | 0.55 | 0.57 | 0.55 | 0.56 | 0.55 | 0.57 | 0.52 | 256+ | 4.6x+ |
| merge | learned keep score, pairwise merges | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 256+ | 4.6x+ |

"Recalls to" is the longest gap still at 80% or more of the arm's own gap-0
recall. 256+ means no decline anywhere on the grid.

Longer training (`perpetual_long.log`, 4,000 steps, same seed):

| Arm | 0 | 32 | 56 | 64 | 128 | 192 | 256 | Cache at gap 256 |
|---|---|---|---|---|---|---|---|---|
| vanilla attention | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 280 entries |
| window | 0.55 | 0.56 | 0.56 | **0.05** | **0.07** | **0.06** | **0.06** | 16 |
| merge (1,500 steps) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 16 |

Merge under pressure (Tests 0c and 0d, 4,000 steps, mean over gaps 0, 32 and 64,
which agree within 0.03). Capacity: `P` facts against 16 slots, four queried.
Late cue: 20 facts, a cue naming 4 of the first 12. The reference rows are what
an ideal policy would score with 16 slots.

| Arm | P = 4 | 8 | 16 | 24 | 32 | Cued A | Uncued A | B |
|---|---|---|---|---|---|---|---|---|
| vanilla attention | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| merge | 1.00 | 1.00 | 0.99 | 0.72 | 0.58 | 0.64 | 0.65 | 0.58 |
| gated sum (`sum`) | 0.37 | 0.35 | 0.33 | 0.29 | 0.24 | | | |
| relative sum (`sum_relative`) | 1.00 | 1.00 | 0.91 | 0.68 | 0.54 | | | |
| window (gaps 0 and 32; 0.06 at 64) | 0.55 | 0.28 | 0.19 | 0.15 | 0.14 | | | |
| depth-mixed K/V | 0.57 | 0.28 | 0.19 | 0.17 | 0.15 | | | |
| reference: one fact per slot, cue ignored | 1.00 | 1.00 | 1.00 | 0.69 | 0.53 | 0.81 | 0.81 | 0.81 |
| reference: cue used | | | | | | 1.00 | 0.53 | 1.00 |

The plateau near 0.55 is a learning phase, not memory. Vanilla attention's loss
sat near 0.8 and then fell to 0.01 between steps 750 and 1,000 of the 4,000-step
schedule; on the 1,500-step schedule, whose learning rate decays sooner, it never
fell. Merge's fell by step 500, in both of its runs (the same seed, so not
independent). The window's never fell in 4,000 steps, likely because about half
its training rows (gaps past 56) are unanswerable for it. So every arm in the
main table that sits at 0.55 is probably undertrained: its horizon stands, its
plateau height does not. Absolute positions did not hurt vanilla attention at
twice the training length.

How each arm behaves, beyond the numbers:

| Arm | What sets the horizon | Past the training range | Depth (2, 4, 6) | bf16 cache | Params | Train time |
|---|---|---|---|---|---|---|
| vanilla attention | nothing seen yet (cache grows instead) | holds to 2x | not run | no change | +0 | 0.9x |
| window | relays climb one layer each: `N x W` | dead before it | first gap at chance 32, 64, 96: scales with `N` | no change | 802.7k | 1x (321 s) |
| fixed think token | same as window | dead before it | (as window) | not run | +128 | 2.5x |
| stretch | the training range | falls within 2 to 4 windows | about the same at 2 and 4 (flat to 128 at both) | no change | +0 | 1.0x |
| anchor | the training range | 0.13 at 4 windows past | not run | no change | +0 | 0.9x |
| depth-mixed K/V | nothing seen yet | holds to 2x | not run | no change | +3% | 1.1x |
| continuous | nothing seen yet | holds to 2x | not run | no change | +2% | 2.4x |
| merge | slot count: about one fact per slot (Test 0c) | holds to 2x | not run | no change | +129 | 1.3x |

Idle test (Test 1), the slow path: a fact, then idle thoughts with no input.
There is no window baseline, since a window that never thinks evicts nothing
while idle.

| Arm | 0 | 32 | 64 | 128 | 256 idle steps |
|---|---|---|---|---|---|
| fixed think token | 0.54 | 0.56 | **0.06** | **0.06** | **0.07** |
| continuous thoughts | 0.56 | 0.56 | 0.57 | 0.55 | 0.57 |

What the scoreboard says:

1. **Merge matches vanilla attention only in the easy case.** Both reach 1.00
   at every gap on Test 0, merge with 16 slots where vanilla attention needs a
   cache that grows with the stream. Its scorer keeps the four value entries pure
   and drops everything else; a value entry already encodes its key at layers 2
   and up, and four entries fit easily in 16 slots. Take either condition away
   and it falls behind vanilla attention, which stays at 1.00. With more facts
   than slots it holds about 17 to 18 facts in 16 slots: selection, not
   compression. With a cue after the facts, it scores the cued and uncued facts
   the same, and under the cue-blind reference. This is learned eviction, which
   is prior art (Dynamic Memory Compression, TOVA, Neural Garbage Collection).
2. **Continuous thoughts and depth-mixed K/V are the only arms whose memory does
   not depend on what training showed them.** They hold to twice the training
   range, and continuous holds through 256 idle steps. Both give the fact a way
   back down the layers (section 3). Depth mixing does it at 1.1x the training
   cost; continuous thoughts at 2.4x, because thought steps run in sequence.
3. **Stretch and anchor beat the window 2.3x, but only inside the trained range.**
   Faded traces never fully leave, and the model learns to read them at the ages
   it trained on. The pinned first entry adds nothing measurable (a sink is not a
   memory).
4. **A fixed think token is filler with extra steps**: same cliff as the window,
   at 2.5x the training time.
5. **Caveats.** One seed per arm. The plateau near 0.55 is a learning phase that
   vanilla attention leaves with a longer schedule (above), so read the horizons,
   not the plateau heights. Differences of a few points (0.48 against 0.55) are
   noise.

**Test 0: the horizon.** `tools/probe_perpetual_toy.py`, logs in
`build/probe_logs/perpetual_*.log`. The verdict comes from one plot: recall
accuracy against gap length.

- Task: associative recall. Four key-value pairs, then a gap of filler, then a
  query marker and the four keys in shuffled order. Chance is 1/16.
- Model, as run: plain transformer, `N = 4`, `d = 128`, `W = 16` plus the ghostmax
  sink, chunks of `C = 8`, `K = 2` thoughts per chunk. Gradients through the whole
  stream. Trained 1,500 steps on gaps from 0 to `8W`, one seed. Eval gaps to `16W`.
- Arms, in the one script:
  - (a) sliding window, no thoughts: the floor;
  - (b) thoughts with a fixed embedding, K/V only: the proposal as first stated;
  - (c) continuous thoughts;
  - (d) no thoughts, depth-mixed K/V (WhiteMatter-style; a committed entry's K/V
    at each layer is made from a learned mix of all its depths, identical to
    vanilla at init).
- Predictions, corrected before the run: the first draft said (a) dies past a gap
  of `W`. That was wrong by section 3's own argument: every filler token is a
  relay, just like a thought, and the first relay can bind a key to its value
  straight from the raw layer-1 entries. So (a) and (b) both carry to about
  `N x W` and die there. (c) and (d) carry past it.

Results, recall by gap in tokens:

| Arm | 0 | 16 | 32 | 48 | 64 | 96 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|
| (a) window | 0.48 | 0.53 | 0.52 | 0.46 | **0.07** | 0.06 | 0.06 | 0.06 |
| (b) fixed think token | 0.55 | 0.56 | 0.56 | 0.56 | **0.06** | 0.05 | 0.07 | 0.07 |
| (c) continuous | 0.55 | 0.58 | 0.57 | 0.57 | 0.55 | 0.55 | 0.56 | 0.53 |
| (d) depth-mixed K/V | 0.55 | 0.56 | 0.58 | 0.56 | 0.56 | 0.56 | 0.55 | 0.55 |

Depth sweep on (a), last gap that recalls and first gap at chance: `N = 2`: 24
and 32. `N = 4`: 48 and 64. `N = 6`: 80 and 96. `N x W` is 32, 64 and 96. The
cliff sits at `N x W` and moves with depth exactly as section 3 says.

- A fixed think token is a filler token with extra steps. Same cliff as (a).
- (c) and (d) show no decline at all out to 256, twice the longest training gap.
- (d) needed almost no departure from vanilla: the mix bias moved 0.023 on
  average, and the layer-0 key put 3% of its weight on the two deepest sources.
  A little downward mixing is enough here.
- The plateau near 0.55 is shared by every arm at short gaps, so it is
  undertraining (1,500 steps, one seed), not the relay. This test reads where the
  cliff is, not the height of the plateau.

**Test 1: idle survival.** The pairs, then `M` idle thought steps (no input; each
step commits one thought and evicts one entry), then the query. Trained on `M`
from 0 to `8W`. Predicted: (b) dies near `N x W = 64` steps, (c) holds unless it
drifts (section 6).

| Arm | 0 | 16 | 32 | 48 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|
| (b) fixed think token | 0.54 | 0.57 | 0.56 | 0.56 | **0.06** | 0.06 | 0.07 |
| (c) continuous | 0.56 | 0.56 | 0.56 | 0.57 | 0.57 | 0.55 | 0.57 |

After 16 idle steps nothing but thoughts is left in the window, so from there on
the fact lives only in thoughts. At 256 steps it has been passed through 240
generations of them. Recall at 256 equals recall at 128, which also answers the
label-free read ("does the answer change when `M` doubles"): no drift at this
scale.

**Test 0b: replace the cut.** Oldest-first eviction deletes one whole entry per
step. Three arms change only that, with no thoughts, on Test 0's filler task.
Positions are window slots, rotated at read time.

- **stretch**: each new entry makes `W + 1`, and the whole window is resampled
  back to `W` slots with a box filter. Nothing is ever cut; old content is blurred
  out.
- **anchor**: the same, with linear interpolation pinned at both ends. Slot 0 is
  the stream's first entry, exact, forever, and the newest slot is exact.
- **merge**: no global resample. Each entry gets a keep score from its own top
  state, and while the window is over `W`, the lowest-scored entry merges into its
  lower-scored neighbor, weighted by softmax of the two scores. Everything else is
  untouched. A dominant score makes the merge an eviction; equal scores make it an
  average. The scorer learns through the merge weights (the Mixture-of-Depths
  trick); which pair merges is a discrete choice. Kin: ToMe, Dynamic Memory
  Compression, and Neural Garbage Collection's learned eviction.

What the resamplers do, worked out before the run (`W = 16`):

- **A fixed-ratio stretch is exponential forgetting, not uniform compression.**
  Each resample keeps `W / (W + 1)` of the content in place, so an entry's total
  weight in the window after `a` new entries is about `e^(-a/W)`: 0.38 after 16,
  0.05 after 48, 0.02 after 64. Its peak weight in any one slot falls faster
  (0.24 after just 8), because it also smears across neighbors. Content of age
  `a` sits near slot `W e^(-a/W)`, so the window is a log-time axis: half the
  slots cover the last `0.7 W` entries, and everything older than about `3 W`
  piles into slot 0 and fades. In HiPPO's terms the cut is LegT (uniform over the
  last `W`), and this stretch is closer to LagT (exponential decay). Uniform
  compression of all history (LegS) would need a ratio of `t / (t + 1)`, which at
  `t = 256` puts 16 steps in every slot and could not hold an exact fact anyway.
- **The anchor acts only through attention.** With both ends pinned, slot 1
  samples at position `W / (W - 1) > 1`, so the first entry never mixes into any
  other slot. It changes every other vector only by being in every step's softmax:
  a sink whose content is the first thing the stream ever saw. A global
  interpolant (a spline or a Legendre fit through all slots) would let it touch
  every slot directly, at the cost of ringing. Interior content decays as in
  stretch (0.33 after 16, 0.01 after 64).
- **Blurring is a low-pass filter along time.** Averaging two different vectors
  gives a shorter one, so a blurred key's logits shrink and it draws less
  attention, and a blurred value is a mix of neighbors. A key-value binding that
  depends on two adjacent entries is the first thing to go.

Predictions: stretch and anchor decline gradually from a gap of about 16 and
reach chance by about 48 to 64, below the plain window, and anchor matches
stretch (a sink is not a memory). Merge: if selection learns, the four bound
pairs stay put while filler churns through the remaining slots, and recall is
flat at every gap with no relay at all. If it does not learn, merge looks like a
blurred window.

First run (`perpetual_resample.log`): the prediction was wrong. Stretch and
anchor recall flat to a gap of 128, twice the window's horizon, then fall at 192
(0.29 and 0.13) and reach chance at 256. Merge ran out of memory (it copied every
layer's K/V per pair merge; now composed into one matrix, checked identical).

Suspected reason, recorded before the check: past `N x W = 64` no relay can carry
the fact, so it must be read straight from the original entries, whose weight at
a gap of 128 is about `e^(-8) = 3e-4`. The toy makes that readable. Filler comes
from its own 16-token vocabulary, so averaging many filler entries cancels toward
their mean and leaves the pairs' tiny share alone in directions filler never
uses, and float32 keeps it to about `1e-7`. The answer is an argmax, so a tiny
component in the right direction is enough. Anchor's interior decays slightly
faster, which fits its earlier fall at 192.

Check: evaluate every arm a second time with the cache rounded to bf16 after
every eviction step (relative precision `2^-8`). Prediction: stretch and anchor
lose the fact once `e^(-a/W)` drops below about `4e-3`, near `a = 89`, so they
fall back to about the window's horizon (still recalling at 64, at chance by
96 to 128). The window, mixed and continuous arms do not move. If stretch still
recalls at 128 under bf16, this explanation is wrong.

Result (`perpetual_matrix.log`): bf16 changes nothing for any arm, to two
decimals at every gap. The explanation above is wrong.

Second explanation, recorded before its check: the relay bound still holds, but
one relay reaches further. A plain window lets a relay read at most `W` entries
back. Stretch lays the window on a log-time axis, so a relay can still read an
entry several windows old at a usable weight (0.14 at age `2W`, 0.05 at `3W`,
far above bf16's floor). Stretch's horizon at `N = 4` (gone between 128 and 256,
half at about 190) implies about 48 tokens per relay, three windows. Check:
stretch at `N = 2`. Prediction: still recalling at 64 to 80, chance by 112 to
128 (the plain window at `N = 2` dies at 32). If it matches `N = 4`, the
horizon is not set by relays and this explanation is wrong too.

Result (`perpetual_stretch_depth2.log`): stretch at `N = 2` recalls 0.54 at 128,
0.13 at 160, chance at 192. Nearly the same as `N = 4`, so the horizon is not
set by relays. Wrong again.

What both depths share: recall is flat exactly to 128, the longest training gap,
and falls just past it. Third explanation, recorded before its check: the model
learns to read the faded originals at whatever age training shows it, and does
not extrapolate past it (continuous and mixed do, to twice the range). bf16 is
harmless if the model has learned to make filler write almost nothing to the
cache, since a tiny value that shares no element with a large one survives any
floating-point format. Check: stretch at `N = 2` trained on gaps to 64 only
(prediction: flat to 64, falling by 80 to 96), and the RMS of committed K/V for
filler against key and value tokens (prediction: filler far smaller).

Result (`perpetual_stretch_traingap4.log`, `perpetual_stretch_norms.log`):

| Stretch, `N = 2` | 0 | 32 | 64 | 80 | 96 | 128 | 160 |
|---|---|---|---|---|---|---|---|
| trained to 64 | 0.65 | 0.58 | 0.56 | 0.51 | 0.39 | 0.10 | 0.07 |
| trained to 128 | 0.56 | 0.56 | 0.56 | 0.56 | 0.56 | 0.54 | 0.13 |

The horizon follows the training range, as predicted: recall falls off within
two to four windows past the longest training gap, whatever that gap is. The
filler prediction was wrong. Filler writes plenty: layer-1 K/V RMS is 1.18/0.57
for filler against 1.68/1.89 for value tokens. So bf16's null result is not
explained by a silent filler. It is also a weaker test than I assumed: rounding
the cache to bf16 moves an untrained model's logits by about 1e-4, relative.

Where this leaves stretch: every path from the pairs to the query passes through
entries that fade by `e^(-1/W)` per step, and a relay that re-reads a faded entry
inherits its fade, so the total fade from pair to query is about `e^(-gap/W)`
however many relays there are. That fits the depth result. The model learns a
readout for the faint traces it saw in training and fails once they are `e^2` to
`e^4` fainter than that. Still open: how a share near `3e-4` at gap 128 is read at all. The check
that settles it is noise added at a fixed fraction of each slot's RMS.

Merge recalls 1.00 at every gap, including gap 0, where every other arm sits at
0.55, and its training loss reaches 0.000. A causality check (edit every token
after position `t`, compare logits up to `t`, every arm) finds no leak.

Trace of the window the query reads (`perpetual_merge_trace.log`), mean over 128
rows:

| Gap | Value's share of its own slot | Key's share of its slot | Filler in those slots |
|---|---|---|---|
| 0 | 1.00 | 1.00 | 0.00 (nothing merged yet) |
| 64 | 1.00 | 0.11 | 0.01 |
| 256 | 1.00 | 0.04 | 0.00 |

The scorer keeps each value entry pure, forever, and discards keys and filler (a
discarded entry is merged into a neighbor with weight near zero). That works
because a value entry is already a binding: at layers 2 and up its K/V records
which key came just before it. Four pure entries hold the whole answer, with no
relay and no rewriting, so depth and gap do not matter. It also explains gap 0:
with keys and filler gone from most training windows, the lookup is easy to
learn, and the learned lookup then works even when the distractors are present.
The other arms stall at 0.55 on the same lookup.

**Tests 0c and 0d: is merge more than the easy case?** Merge matched vanilla
attention on Test 0 because what matters there is known when it is written and
four facts fit easily in 16 slots. These two tests remove each condition. Both:
`W = 16`, 32 keys, 16 values (chance 0.06), trained 4,000 steps on gaps 0 to 64,
evaluated at gaps 0, 32 and 64. Arms: vanilla attention (ceiling) and merge.

A correction to how the late-cue test was first described: with a fixed cache,
nothing can recover a fact dropped before the cue arrives, so a cue only tells
designs apart if the room runs out after it.

- **0c, capacity** (`--gap-kind capacity`): `P` pairs, `P` in {4, 8, 16, 24, 32},
  drawn per batch, then four of them queried. Merge needs one slot per fact (a
  value entry carries its key), so `P = 24` and 32 do not fit.
  Prediction: vanilla attention high at every `P`. Merge near 1.00 to `P = 16`;
  above that, either a wall at one fact per slot (about 0.69 at `P = 24`, 0.53 at
  32, counting chance on the rest) or more than that, if merged slots hold two
  facts at once.
- **0d, late cue** (`--gap-kind cue`): 12 pairs (A), a cue naming 4 of them, 8
  more pairs (B), a gap, then two queries from A and two from B. All 20 do not
  fit; the 4 cued A pairs plus B (12) do. A's keep scores were fixed before the
  cue, so to pass, merge must learn a relay: the cue's own entries (each is the
  key, restated) read their answers while A is still in the window, and A's
  entries are scored to go first. Read three numbers: recall on cued A, on B, and
  on A pairs the cue did not name. Cued far above uncued means the cue is used.
  Prediction: vanilla attention high on all three (it keeps everything). Merge:
  open. Either the relay (cued A and B high, uncued A low), or no use of the cue
  (cued and uncued A about equal, at the share of A it happened to keep).

Results (`perpetual_capacity.log`, `perpetual_cue.log`; table in the scoreboard).
Vanilla attention: 1.00 on every cell of both tests.

- **0c: the wall, as predicted.** Merge is 0.99 to `P = 16`, then 0.72 at 24 and
  0.58 at 32 (predicted wall: 0.69 and 0.53). Solving recall = `f/P` plus chance on
  the rest gives `f` of about 17 at `P = 24` and 18 at 32: one fact per slot, plus
  a fact or two that merged slots might carry. The memory budget is not the limit:
  each slot is 128 numbers per layer, and 32 key-value facts need under 300 bits. A softmax-weighted
  average of two entries just does not keep both readable.
- **0d: the cue goes unused.** Cued A 0.64, uncued A 0.65, B 0.58. Cued and uncued
  are equal within noise (about 0.015, from 1,024 queries each), so the second
  prediction holds: merge does not use the cue. All three are also under the 0.81
  that keeping any 16 of the 20 facts would give, so it holds about 12. Two
  qualifications. Merge's loss sat near 2.4 until step 3,000, broke at about
  3,250, and was still falling (1.11) when the schedule ended, so this run is
  undertrained, and whether the relay is learnable at all stays open. And the
  limit is structural: an entry's keep score is read once, from its own top state
  when it is written, so nothing that comes later can raise it. Only the relay
  gets around that. Rescoring old entries by how much the current tokens attend
  to them would let the cue protect A directly, but that is H2O and TOVA again.

Verdict on merge: drop it as a direction, keep it as the eviction baseline. Its
Test 0 win came from the easy case, and in both harder ones it behaves like known
learned eviction.

**Test 0e: summing instead of averaging** (arm `sum`). Merge's two weights
always add to 1, so a merged slot is an average, and averaging halves a key's
match: a query that scores `m` against entry A and nothing against B scores
`m/2` against their average, and attention weight goes as `exp(score)`, so a
fact fades each time its slot is merged again. A sum keeps the full `m`. The
values are the other half: reading a summed slot returns `v_A + v_B`, and the
model must pull out the one it asked for. A plain 1 + 1 sum gives the keep score
no gradient, so `sum` gives each entry its own sigmoid gate: both open is a sum,
one shut is an eviction, both at 0.5 is merge's average. At init it is exactly
merge (checked). Same capacity test as 0c; the run also prints the share of
merges that sum, evict or blend.

Prediction, written before the run: 1.00 to `P = 16`, as merge. At 24 and 32,
either the same wall as merge (about 0.72 and 0.58), meaning superposed values
are not readable even at full key strength, or clearly above it (0.63 or more at
`P = 32`), meaning summed slots hold more than one fact. Two readable facts per
slot would give 1.00 at both. If the gates stay near 0.5 (few sums), the test
says nothing about summing, only that training did not find it.

Result (`perpetual_sum_capacity.log`): `sum` never learned the lookup. Recall
0.37, 0.35, 0.33, 0.29, 0.24 at `P` = 4 to 32, against merge's 1.00 at `P = 4`;
loss stayed near 1.7 (merge's broke to 0.6 at step 1,250). The gates did open (34
to 45% of merges at `P` of 16 or more were sums) but never shut: no merge at any
`P` had a weight under 0.1, so every filler entry kept a share and was summed
into the fact slots. The cause is the gate's form: a sigmoid evicts only at an
absolute low score, while merge's softmax evicts whenever one entry outscores the
other. So this tested a parameterization, not summing. Readable superposition is
still untested.

**Test 0e2: sum with merge's relative scores** (arm `sum_relative`). Merge's
softmax pair divided by its larger weight: the higher-scored entry always keeps
weight 1, the other gets `exp(-gap)`. Equal scores sum, a large gap evicts, and
only score differences matter, as in merge. It also fixes a second weakness of
averaging: a kept fact never shrinks when filler is merged into it. Same test.
Prediction: it learns the lookup (near 1.00 to `P = 16`), since eviction works
as in merge; if it does not, summing filler at init is what blocks learning. At
24 and 32 the read is the same as 0e's: merge's wall, or 0.63 or more at
`P = 32` if summed slots hold more than one fact.

Result (`perpetual_sum_relative_capacity.log`): it learned the lookup, later than
merge (loss broke at about step 2,250 against 1,250), and hit the same wall:
1.00, 1.00, 0.91, 0.68, 0.54 at `P` = 4 to 32 (merge: 1.00, 1.00, 0.99, 0.72,
0.58; the one-fact-per-slot wall: 0.69, 0.53). That is about 16 facts in 16
slots. The gate log says why: given a free choice, the model evicts. At `P` of 16
or more, about 80% of merges were evictions and 1 to 2% were sums, though equal
scores would have summed at no cost. So summing raw K/V entries into a softmax
slot does not buy a second fact here: the key keeps its full match, but the two
values arrive added together, and the model found it better to drop one.

Verdict on summing: no gain over merge. Any rule that combines raw K/V entries,
averaged or summed, holds about one fact per slot in this toy. Holding more needs
the value bound to its key before the sum, which is an outer product `v kᵀ`:
linear attention, Infini-attention's memory, Gated DeltaNet. That is the
recurrent baseline Test 2 already plans to compare against, not a new mechanism.

**Test 0f: depth-mixed K/V under capacity** (arms `window`, then `mixed`). Same
capacity test as 0c. Continuous thoughts are not taken further in this toy:
Praxis's looping models (`num_layers` below `depth`) already feed the top state
back in at the bottom, which is the same downward channel. The window is the
floor, never run on capacity before; mixed is the window plus the depth mix, so
the read is mixed against window, cell by cell.

Prediction, written before the run. Window: falls with gap, near chance at 64
(that is `N x W`, its Test 0 horizon), and falls with `P` too. Mixed: flat across
gaps 0, 32 and 64, since relays no longer climb. On `P`, open. A relay entry
offers one key per head per layer (16 here), so in principle one entry could
carry several facts, but a relay reading several facts adds their values
together, the same problem that stopped summing. So either mixed falls to about
merge's wall at 24 and 32, or it holds more. Both may also sit on the 0.55
plateau (mixed did at 1,500 steps in Test 0); if so, read each arm's fall from
its own `P = 4` level. The user expects mixing may not work well at this size.

Result (`perpetual_mixed_capacity.log`). The horizon prediction held: window is
at chance at gap 64 for every `P`, mixed is 0.56 there, the same as at gap 0. The
capacity question got no answer, because neither arm learned the lookup. Both
losses stayed near 2.0 for all 4,000 steps, and recall at gaps 0 and 32 is the
same for both, cell by cell: 0.55, 0.28, 0.19, 0.16, 0.15 at `P` = 4 to 32.
Solving for facts held gives 2 to 3 at every `P`, which is the 0.55 plateau of
Test 0 (2 of 4 facts) carried to more facts. The plateau is a learning failure,
not a memory limit: at gap 0 with `P = 4` every fact is still inside the window,
and the window still gets only 0.54. Arms that keep their entries (vanilla
attention, merge, `sum_relative`) all leave the plateau; the two that lose
entries and must relay never did. The mix moved a little (router drift 0.042,
8% of layer 0's key weight on the deepest two sources), so mixing was on, but it
did not make the lookup easier to learn.

What this leaves: depth mixing removes the horizon on a second task, and its
capacity is untested until something gets the window arms off the plateau. The
standard fix is a curriculum (short gaps and few facts first, widening during
training).

**Test 2: natural text.** A small LM on long documents (books, code) with
`W` = 128 to 256 and stitched rows. Compare loss against a sliding window at the
same `W` (floor), full attention over the same span (ceiling), and the Gated
DeltaNet hybrid at matched state bytes (the recurrent baseline). Count each
thought as one token of compute. The read is loss against position in the
document: if the relay works, the curve keeps falling deep into long documents
where the sliding window's has flattened.

**Test 3: the two clocks.** Only after 0 to 2 hold, and only in a world with an
outcome (wake_sleep.md step 0). The eviction-pressure trigger and the idle rate
get tested here.

---

## 10. Open questions

- Does oldest-first eviction beat learned eviction (Neural Garbage Collection) at a
  matched budget? Oldest-first has no policy to learn; its cost is that it throws
  out something useful on every step. Tests 0b to 0d answer it for the toy:
  learned merging wins only when importance is known at write time and the facts
  fit. With more facts than slots it keeps one per slot, and it ignores a later
  cue (its score is fixed at write time). Open: whether the relay through the
  cue's entries is learnable with longer training, and whether continuous
  thoughts or depth-mixed K/V hold more than one fact per slot. Summing entries
  instead of averaging them does not (Test 0e); more than one fact per slot
  needs outer-product memory, which is linear attention. Depth-mixed K/V is
  untested on capacity: it and the window both stayed on the plateau (Test 0f).
- Thoughts per input: a fixed ratio, the eviction-pressure trigger, or halting?
- For byte-latent: thoughts at the byte level or the patch level? Patch level is
  the natural fit, since the trunk already runs once per patch.
- Retrofitting a pretrained model: pause tokens needed pretraining with the tokens,
  while AbridgeKV worked with fine-tuning on about 2B tokens at 4B parameters.
  Praxis trains from scratch, so this matters less here.
