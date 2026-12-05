# Generation cache: what caches, what is refused, and how byte-latent could

> Status: **13 attention entries cache exactly, everything else recomputes**
> (2026-12-05). The cost side is measured in [decode_cost.md](decode_cost.md);
> this note is the correctness side and the work left.

---

## 1. How it works now

Generation runs through `PraxisForCausalLM.prepare_inputs_for_generation`. Once
anything is cached, it hands the model only the new tokens, and each attention
module reads and writes its own slot of a `PraxisCache`, keyed by `current_depth`.
That is right only if **every** layer caches and every forward runs the **same
depths in the same order**.

`cache_refusal()` checks both before the first step. A refused model recomputes
the whole sequence every step: slower, never wrong. The reason is printed once per
model (`[CACHE] decoding without a cache: ...`). Refused today:

| Refusal | Why it cannot cache exactly |
|---|---|
| any encoder (byte-latent, CALM, abstractinator) | the trunk counts patches, generation counts bytes (section 4) |
| `--halting-type` other than none | KL halting decides depth from the KL averaged over every position, so a one-token step halts where a full recompute would not |
| `--controller-type` other than base | layer order chosen per forward; slots are keyed by depth |
| any `--router-type` | Mixture-of-Depths skips tokens per layer (K/V gaps); merge routers are untested, probably exact |
| `--memory-type` other than none | `NeuralMemState` is built to cross decode steps, but generation does not carry `current_state` between them |
| `--decoder-type` other than sequential, `--mono-type`, `use_reason` | depth numbering differs from what the slots expect |
| `--block-type` other than transformer | no tested cache path |
| an attention module without `supports_cache` | it keeps no cache, so it would see only the new tokens |

Attention modules that declare `supports_cache`, each held to full-recompute logits
by `tests/attention/test_cache.py` (every registry entry the check allows, weights
perturbed so zero-init gates are awake):

- `vanilla` (`VanillaMHA._cached_forward`)
- `modular`, except `mega`, `stickbreaking`, `differential`, `linear` and THC
- `infini` and every Arc profile (memory, z, live-segment K/V tail, pos)
- `gated_delta` (state plus the convolution's last 3 inputs)

**Found while building the check:** before it, those five modular modes cached
anyway, and web chat defaults to `use_cache=True`. Mega's EMA, THC's convolutions
and stick-breaking drifted by 27-41 logits from a full recompute (wrong text), and
differential and linear raised on the first cached step.

## 2. What a cache is worth here

[decode_cost.md](decode_cost.md): at our sizes and batch 1, decode is
dispatch-bound. About 32 of 42 ms per forward is fixed launch cost, so a perfect
cache caps at 1.3x at a 1024-byte context. That is a statement about small models
at short context, not about caching. The length-dependent part grows with context
and with width, and at long context or larger models it is most of the forward:
there the cache stops being optional. For `gated_delta` it is also the point of the
architecture: a token costs the same at any context length.

## 3. Lifting the other refusals

- **SelfAttention family (5 entries, and the `gated_delta_hybrid` attention
  layer).** A K/V cache on the plain path. RoPE, learned-rate RoPE, ALiBi and NoPE
  already take a position offset; the ghost key is a constant zero key and caches
  trivially. Staged projections (kuramoto) need their output stage's `route`
  passes checked; the coarse-to-fine layout stays refused. This is the next piece
  and lifts the hybrid.
- **Kaleidoscope (17 entries).** Its mirrors are in ratio coordinates and resampled
  to the live `[T, T]`, so growing the sequence moves every earlier row, and deeper
  layers see different K/V than they cached. No exact cache without re-anchoring
  the mirrors to absolute positions. decode_cost.md measured an approximate one as
  argmax-identical on one checkpoint.
- **SSOG, ArcSSOG, product-key, syntaxes.** Unexamined.
- **Halting.** Exact caching is impossible while depth is one decision per forward.
  Options: a fixed depth at inference, or per-token exits with the skipped depths'
  slots filled from the exit state (the early-exit literature's state copying).
- **Controllers.** Key slots by layer instead of depth, where each layer runs once
  per forward.
- **Routers.** Merge routers: test them; likely exact. Mixture-of-Depths: the K/V
  of skipped tokens would have to be written anyway or masked.
- **Titans memory.** Carry `NeuralMemState` in `PraxisCache` instead of
  `current_state`.
- **Document boundaries.** Cached tokens continue the cached document; a separator
  at the very end of a prompt is not seen by layers that already cached it.
- **Speculative decoding (MTP).** Has no cache today. With one, rejected drafts
  must be rolled back: K/V crops, but a recurrent state (gated_delta, Infini's
  memory) needs a checkpoint per draft position, or a recompute from the last
  accepted one.

## 4. Byte-latent: yes, it can cache, and this is how it would scale

The stack is causal under append (measured in decode_cost.md: settled logits move
by at most 1.3e-5 when a byte is appended, zero argmax flips). Space patching is
prefix-monotone and cuts at documents, the local layers have a bounded reach, and
no byte reads the open patch's latent: a byte reads the last **closed** patch. So
the trunk only has to run when a patch closes, and every other byte step is
byte-level work of fixed size.

Per new byte:

1. **Local encoder** over the last W bytes plus the new one, where W is its reach
   (28 bytes for the line's conv layers). Recomputing a fixed window is exact,
   costs the same at any context, and needs no per-layer state. The hash n-gram
   embeddings need the last n-1 bytes, inside the same window.
2. **Patcher**: did a patch close? Usually not (about 7 bytes a patch).
3. **If one closed**: pool it, and run the trunk on that one new position against
   its cache (K/V for attention, the state for gated_delta). Trunk positions are
   patch indices, so offsets are in patches.
4. **Local decoder** over the byte window, reading the last closed patch's trunk
   output, and the classifier on the new byte.

Cost per byte: the fixed window, plus one trunk position every ~7 bytes. With
gated_delta in the trunk that trunk step is constant too, so the whole decode is
flat in context length. With attention it grows with patches, not bytes.

What the build touches: a byte counter beside `past_length()` (which counts
patches) so `prepare_inputs_for_generation` slices bytes; the encoder's
encode/decode split so closed patches are pooled once; the trunk forward on one
patch; the open-patch window; and the speculative path, which is what byte-latent
models with MTP use today and would need its rollback (section 3). Entropy
patching would also cache its entropy model. Kaleidoscope trunks (the older
abstractinator line) are approximate at best (section 3); the current line's
trunks (`self_attention`, `gated_delta_hybrid`, kuramoto) are not.

## 5. Next

1. SelfAttention plain-path K/V cache: lifts `self_attention` and the
   `gated_delta_hybrid` (token mode).
2. Byte-latent trunk cache, local layers recomputed over a fixed window (section
   4), first on `--gdn`.
3. The `.item()` graph breaks in decode_cost.md, so a decode step compiles; at
   current sizes that is the larger speedup.

## To judge

- Whether to go after exactness for kaleidoscope and halting, or accept refusal.
- Whether the byte-latent cache should land before or after the compile work.
