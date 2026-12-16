"""How far does each depth move a word away from its mean?

A word's static embedding is roughly the mean of its senses; a contextual model
moves each occurrence away from it, depth by depth. The contextualization index
of one depth is the share of a word's representational variance that the word's
identity leaves unexplained: one minus the adjusted eta^2 of word identity
(research thread ``mean_of_meanings``). 0 is a static embedding; 1 means the
word says nothing about its representation.

THE PROBE SET. Word-in-Context (WiC) pairs from the training and validation
splits, loaded once per process: PROBE_LEMMAS lemmas, chosen by a fixed hash,
each with its first PAIRS_PER_LEMMA labeled pairs. Every sentence is one row,
read with a beginning-of-sequence token so no target sits at position 0. A
depth's representation of an occurrence is the mean of its states over the
word's tokens, or over the patches whose bytes overlap the word in a
byte-latent model.

WHAT WAS SAID AND WHAT COMES NEXT. The index above is measured against the
word just given. A model trained to predict also holds the opposite reference,
a belief state: what its prefix implies about the future. The same statistic,
grouped two other ways, places each depth between the two. At up to
UNITS_PER_ROW evenly spaced positions of every probe sentence, a unit's state
is grouped by the unit it just read (the current share) and by the unit that
follows it (the next share), each an adjusted eta^2 over the same
standardized features. A unit is a token, or a patch in a byte-latent model,
keyed by its bytes. Text is not deterministic, so even a perfect predictor
leaves the next share below 1; the ceiling belongs to the text, the same for
every model read on it. A model that sees the following token in its input (a
bidirectional encoder) reads the next share off that input.

THE DEPTHS. The input to the first decoder block, then the output of every
block call in order, so a recurrent or equilibrium loop is read at each step.

THE READS, each per depth on standardized features:

    val_contextualization       the index at the last depth, the state the head
                                reads
    val_contextualization_peak  the index at the depth where sense retrieval
                                peaks
    val_sense_retrieval         that peak: mean reciprocal rank of each
                                same-sense partner among all probe occurrences
    val_sense_separation        the best depth's ROC AUC of cosine for same vs
                                different sense (0.5 = chance)
    val_current_share           at the last depth, the share of a unit's state
                                explained by the unit it just read
    val_next_share              at the last depth, the share explained by the
                                unit that follows

Reads it cannot take (no decoder blocks, no tokenizer, WiC unavailable, states
that do not line up with tokens or patches) are left out. ``LATEST`` keeps the
last full per-depth reading for the paper build.
"""

import hashlib
from collections import defaultdict
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor, nn

# Probe-set size: fixed, so readings compare across runs. Definitions of the
# read, never tuned per run.
PROBE_LEMMAS = 256
PAIRS_PER_LEMMA = 4
MIN_OCCURRENCES = 4
UNITS_PER_ROW = 4
CHUNK_ROWS = 256

_WARNED = set()


def _warn_once(message: str) -> None:
    if message not in _WARNED:
        _WARNED.add(message)
        print(f"[VALIDATION] {message}")


# The last per-depth reading: {"step", "depths": [{"index", "separation",
# "retrieval"}, ...]}. Read by praxis/pillars/contextualization.py.
LATEST: Optional[dict] = None


@lru_cache(maxsize=1)
def probe_set() -> Optional[Tuple[tuple, tuple, tuple]]:
    """``(occurrences, lemmas, pairs)``: occurrences are ``(text, start, end)``
    character spans, ``lemmas[i]`` the lemma index of occurrence ``i``, and
    pairs ``(i, j, label)``. None when WiC cannot be loaded."""
    try:
        from datasets import load_dataset

        wic = load_dataset("aps/super_glue", "wic")
    except Exception:
        return None
    by_lemma = defaultdict(list)
    for split in ("train", "validation"):
        for ex in wic[split]:
            if len(by_lemma[ex["word"]]) < PAIRS_PER_LEMMA:
                by_lemma[ex["word"]].append(ex)
    eligible = [w for w, exs in by_lemma.items() if len(exs) == PAIRS_PER_LEMMA]
    chosen = sorted(eligible, key=lambda w: hashlib.md5(w.encode()).hexdigest())
    chosen = sorted(chosen[:PROBE_LEMMAS])
    index, occurrences, lemmas, pairs = {}, [], [], []
    for lemma_id, word in enumerate(chosen):
        for ex in by_lemma[word]:
            ids = []
            for k in ("1", "2"):
                key = (ex["sentence" + k], ex["start" + k], ex["end" + k])
                if key not in index:
                    index[key] = len(occurrences)
                    occurrences.append(key)
                    lemmas.append(lemma_id)
                ids.append(index[key])
            if ids[0] != ids[1]:
                pairs.append((ids[0], ids[1], int(ex["label"])))
    return tuple(occurrences), tuple(lemmas), tuple(pairs)


def token_span(tokenizer, text: str, start: int, end: int) -> Optional[tuple]:
    """Token ids for ``text`` (BOS first, when the tokenizer has one) and the
    ``[first, last)`` token positions covering characters ``[start, end)``."""
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    if not ids:
        return None
    if len(ids) == len(text.encode("utf-8")):  # one token per byte
        first = len(text[:start].encode("utf-8"))
        last = len(text[:end].encode("utf-8"))
    else:
        ends = [len(tokenizer.decode(ids[: k + 1])) for k in range(len(ids))]
        covering = [
            k
            for k in range(len(ids))
            if ends[k] > start and (ends[k - 1] if k else 0) < end
        ]
        if not covering:
            return None
        first, last = covering[0], covering[-1] + 1
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None:
        ids, first, last = [bos] + ids, first + 1, last + 1
    return ids, first, last


def pick_units(ids: List[int], special) -> List[Tuple[int, tuple, tuple]]:
    """Up to UNITS_PER_ROW evenly spaced token positions ``t`` whose token and
    successor are text, as ``(t, current key, next key)``."""
    eligible = [
        t
        for t in range(len(ids) - 1)
        if ids[t] not in special and ids[t + 1] not in special
    ]
    chosen = [eligible[i] for i in _spread(len(eligible))]
    return [(t, (ids[t],), (ids[t + 1],)) for t in chosen]


def pick_patches(
    ids: List[int], ends: List[int], special
) -> List[Tuple[int, tuple, tuple]]:
    """The same over trunk patches: patch ``p`` covers input positions
    ``(ends[p-1], ends[p]]``; keys are the bytes of patch ``p`` and of ``p+1``,
    both inside the row and free of special tokens."""
    eligible, keys = [], []
    for p in range(len(ends) - 1):
        start = ends[p - 1] + 1 if p else 0
        current = tuple(ids[start : ends[p] + 1])
        following = tuple(ids[ends[p] + 1 : ends[p + 1] + 1])
        if (
            current
            and following
            and ends[p + 1] < len(ids)
            and not any(i in special for i in current + following)
        ):
            eligible.append(p)
            keys.append((current, following))
    return [(eligible[i], *keys[i]) for i in _spread(len(eligible))]


def _spread(n: int) -> List[int]:
    m = min(n, UNITS_PER_ROW)
    if m <= 1:
        return list(range(m))
    return sorted({round(j * (n - 1) / (m - 1)) for j in range(m)})


def _special_ids(tokenizer) -> set:
    special = set(getattr(tokenizer, "all_special_ids", None) or [])
    for name in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if getattr(tokenizer, name, None) is not None:
            special.add(getattr(tokenizer, name))
    return special


def _patch_ends(model: nn.Module, input_ids: Tensor) -> Optional[Tensor]:
    """``[B, P]`` last input position each trunk patch has read, for a
    byte-latent encoder; None for a token-level model."""
    encoder = getattr(model, "encoder", None)
    if encoder is None or not hasattr(encoder, "trunk_token_ends"):
        return None
    try:
        patch_lengths = encoder.encode(input_ids)[2]
        return encoder.trunk_token_ends(patch_lengths)
    except Exception:
        return None


def _span_weights(
    spans: List[tuple], length: int, patch_ends: Optional[Tensor], device
) -> Tuple[Optional[Tensor], Optional[Tensor]]:
    """Averaging weights over token positions ``[B, T]`` and over patches
    ``[B, P]`` (None without patches) for each row's target span."""
    tokens = torch.zeros(len(spans), length, device=device)
    for r, (first, last) in enumerate(spans):
        tokens[r, first:last] = 1.0 / (last - first)
    if patch_ends is None:
        return tokens, None
    ends = patch_ends.to(device)
    starts = torch.cat([torch.zeros_like(ends[:, :1]), ends[:, :-1] + 1], dim=1)
    first = torch.tensor([s[0] for s in spans], device=device).unsqueeze(1)
    last = torch.tensor([s[1] for s in spans], device=device).unsqueeze(1)
    hit = ((starts < last) & (ends >= first)).float()
    patches = hit / hit.sum(dim=1, keepdim=True).clamp_min(1.0)
    return tokens, patches


@torch.no_grad()
def depth_states(
    model: nn.Module, tokenizer, occurrences: tuple, aligned: bool = False
) -> Optional[dict]:
    """Per depth, ``spans``: ``[N, D]`` target representations, and ``units``:
    ``[M, D]`` sampled unit states (None when some depth could not be sampled),
    with ``current`` and ``next``, the ``[M]`` group of each sampled unit. None
    when the model cannot be read."""
    model = getattr(model, "_orig_mod", model)
    decoder = getattr(model, "decoder", None)
    blocks = list(getattr(decoder, "locals", []) or [])
    if not blocks or tokenizer is None:
        return None
    rows = [token_span(tokenizer, *occ) for occ in occurrences]
    if any(r is None for r in rows):
        return None
    pad = getattr(tokenizer, "pad_token_id", None) or 0
    special = _special_ids(tokenizer)
    device = next(model.parameters()).device
    keys: Dict[tuple, int] = {}
    current_groups: List[int] = []
    next_groups: List[int] = []
    per_chunk: List[List[Tensor]] = []
    per_chunk_units: List[List[Optional[Tensor]]] = []
    for c in range(0, len(rows), CHUNK_ROWS):
        chunk = rows[c : c + CHUNK_ROWS]
        length = max(len(ids) for ids, _, _ in chunk)
        input_ids = torch.full((len(chunk), length), pad, dtype=torch.long)
        for r, (ids, _, _) in enumerate(chunk):
            input_ids[r, : len(ids)] = torch.tensor(ids)
        input_ids = input_ids.to(device)
        spans = [(first, last) for _, first, last in chunk]
        patch_ends = _patch_ends(model, input_ids)
        tokens, patches = _span_weights(spans, length, patch_ends, device)
        picked_rows, picked_units = [], []
        for r, (ids, _, _) in enumerate(chunk):
            if patch_ends is None:
                units = pick_units(ids, special)
            else:
                units = pick_patches(ids, patch_ends[r].tolist(), special)
            for unit, current, following in units:
                picked_rows.append(r)
                picked_units.append(unit)
                current_groups.append(keys.setdefault(current, len(keys)))
                next_groups.append(keys.setdefault(following, len(keys)))
        picked_rows = torch.tensor(picked_rows, dtype=torch.long, device=device)
        picked_units = torch.tensor(picked_units, dtype=torch.long, device=device)
        unit_length = length if patch_ends is None else patch_ends.size(1)
        captured: List[Tensor] = []
        captured_units: List[Optional[Tensor]] = []

        def reduce(hidden) -> None:
            if not torch.is_tensor(hidden) or hidden.dim() != 3:
                return
            if hidden.size(1) == tokens.size(1):
                weights = tokens
            elif patches is not None and hidden.size(1) == patches.size(1):
                weights = patches
            else:
                return
            captured.append(torch.einsum("bt,btd->bd", weights, hidden.float()))
            captured_units.append(
                hidden[picked_rows, picked_units].float()
                if hidden.size(1) == unit_length
                else None
            )

        def before(_module, args, kwargs):
            if not captured:
                reduce(args[0] if args else kwargs.get("hidden_states"))

        def after(_module, _args, output):
            reduce(output[0] if isinstance(output, (tuple, list)) else output)

        handles = []
        for block in blocks:
            handles.append(block.register_forward_pre_hook(before, with_kwargs=True))
            handles.append(block.register_forward_hook(after))
        try:
            labels = input_ids if aligned else input_ids[:, 1:].contiguous()
            model(input_ids=input_ids, labels=labels)
        finally:
            for handle in handles:
                handle.remove()
        if len(captured) < 2:
            return None
        per_chunk.append(captured)
        per_chunk_units.append(captured_units)
    # An adaptive loop can stop at different steps per chunk: keep the depths
    # every chunk reached.
    depths = min(len(c) for c in per_chunk)
    spans_out = [torch.cat([c[d] for c in per_chunk]) for d in range(depths)]
    sampled = all(u is not None for c in per_chunk_units for u in c[:depths])
    units_out = (
        [torch.cat([c[d] for c in per_chunk_units]) for d in range(depths)]
        if sampled and current_groups
        else None
    )
    return {
        "spans": spans_out,
        "units": units_out,
        "current": torch.tensor(current_groups, dtype=torch.long),
        "next": torch.tensor(next_groups, dtype=torch.long),
    }


def standardize(x: Tensor) -> Tensor:
    """Each feature to zero mean and unit variance over the rows."""
    x = x.double()
    return (x - x.mean(0)) / (x.std(0, unbiased=False) + 1e-8)


def contextualization(x: Tensor, groups: Tensor, min_size: int = MIN_OCCURRENCES):
    """1 - adjusted eta^2 of ``groups`` over rows ``x`` standardized across all
    rows, using the groups with at least ``min_size`` rows; None when fewer than
    two qualify."""
    counts = torch.bincount(groups)
    keep = counts[groups] >= min_size
    x, groups = x[keep], groups[keep]
    k = int((counts >= min_size).sum())
    n = x.size(0)
    if k < 2 or n <= k:
        return None
    sums = torch.zeros(int(groups.max()) + 1, x.size(1), dtype=x.dtype, device=x.device)
    sums.index_add_(0, groups, x)
    means = sums / torch.bincount(groups).clamp_min(1).unsqueeze(1).to(x.dtype)
    within = (x - means[groups]).pow(2).sum()
    total = x.pow(2).sum()
    return float((within / (n - k)) / (total / (n - 1)))


def roc_auc(scores: Tensor, labels: Tensor) -> Optional[float]:
    """Probability that a positive outscores a negative, ties counted half."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return None
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)
    return float((diff > 0).double().mean() + 0.5 * (diff == 0).double().mean())


def retrieval_mrr(units: Tensor, pairs: Tensor) -> Optional[float]:
    """Mean reciprocal rank of each partner among every other row, both
    directions, for unit rows ``[N, D]`` and positive ``pairs`` ``[M, 2]``."""
    if pairs.numel() == 0:
        return None
    a = torch.cat([pairs[:, 0], pairs[:, 1]])
    b = torch.cat([pairs[:, 1], pairs[:, 0]])
    sims = units[a] @ units.T
    rows = torch.arange(a.numel(), device=units.device)
    sims[rows, a] = -float("inf")
    target = sims[rows, b].unsqueeze(1)
    above = (sims > target).sum(1).double()
    ties = (sims == target).sum(1).double() - 1
    return float((1.0 / (1.0 + above + ties / 2)).mean())


def read_depths(states: List[Tensor], lemmas: tuple, pairs: tuple) -> List[dict]:
    """The three reads at every depth."""
    device = states[0].device
    groups = torch.tensor(lemmas, device=device)
    pair_t = torch.tensor(pairs, device=device)
    positive = pair_t[pair_t[:, 2] == 1][:, :2]
    out = []
    for x in states:
        z = standardize(x)
        units = z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)
        cos = (units[pair_t[:, 0]] * units[pair_t[:, 1]]).sum(1)
        out.append(
            {
                "index": contextualization(z, groups),
                "separation": roc_auc(cos, pair_t[:, 2]),
                "retrieval": retrieval_mrr(units, positive),
            }
        )
    return out


def read_shares(
    units: List[Tensor], current: Tensor, following: Tensor
) -> List[dict]:
    """Per depth, the adjusted eta^2 of the unit just read and of the unit
    that follows, over standardized features."""
    out = []
    for x in units:
        z = standardize(x)
        shares = {}
        for name, groups in (("current_share", current), ("next_share", following)):
            unexplained = contextualization(z, groups.to(z.device))
            shares[name] = None if unexplained is None else 1.0 - unexplained
        out.append(shares)
    return out


def context_probe(
    model: nn.Module, tokenizer, aligned: bool = False, step: Optional[int] = None
) -> Dict[str, float]:
    """The contextualization reads, keyed as logged. A model the probe cannot
    run is reported once and left unread."""
    global LATEST
    data = probe_set()
    if data is None:
        return {}
    occurrences, lemmas, pairs = data
    was_training = model.training
    model.eval()
    try:
        states = depth_states(model, tokenizer, occurrences, aligned)
    except Exception as error:
        _warn_once(f"contextualization probe skipped: {error!r}")
        states = None
    finally:
        model.train(was_training)
    if states is None:
        return {}
    depths = read_depths(states["spans"], lemmas, pairs)
    if states["units"] is not None:
        shares = read_shares(states["units"], states["current"], states["next"])
        depths = [{**d, **share} for d, share in zip(depths, shares)]
    LATEST = {"step": step, "depths": depths}
    stats: Dict[str, float] = {}
    if depths[-1]["index"] is not None:
        stats["val_contextualization"] = depths[-1]["index"]
    scored = [d for d in depths if d["retrieval"] is not None and d["index"] is not None]
    if scored:
        peak = max(scored, key=lambda d: d["retrieval"])
        stats["val_contextualization_peak"] = peak["index"]
        stats["val_sense_retrieval"] = peak["retrieval"]
    separations = [d["separation"] for d in depths if d["separation"] is not None]
    if separations:
        stats["val_sense_separation"] = max(separations)
    for name in ("current_share", "next_share"):
        if depths[-1].get(name) is not None:
            stats[f"val_{name}"] = depths[-1][name]
    return stats
