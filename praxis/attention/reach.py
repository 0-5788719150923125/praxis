"""ReachAttention: attention that can buy a longer look back.

InfiniAttention (praxis/attention/infini.py) cuts the sequence into segments, attends
within one, and reads everything older from a compressed memory. Here that memory is
the first rung of a ladder, and the older segments themselves are the rest:

======  ==========================================================================
rung    what the position reads beyond its own segment and the one before it
======  ==========================================================================
0       nothing
1       the compressed memory of everything older
2-5     1, 2, 4 and 8 more of the older segments, word for word
======  ==========================================================================

**One softmax.** Window, segments and memory are parts of one ghostmax distribution. A
part enters by its log-sum-exp, so a position that reads every segment gets exactly
what full attention gives, and one that reads fewer gets the same attention over fewer
keys. The memory stands for the keys that were not read: each weighs ``exp(b)``, ``b``
learned per head and 0 at the start.

**The fuzzy cache finds the page.** Segments are read in the order of the weight the
memory gives them, so looking something up costs little and reading it costs more.

**Passes.** Each rung asks again with a query moved by what the rungs below it found, a
learned map per head that starts at zero. Depth of reading is the second axis of depth,
beside the loops of the solve.

**Held.** Under a sale (praxis/ladders.py) a purchase is read once, by the next loop,
and its findings stay in every later loop's softmax until the next purchase. The window
is read afresh every loop. Information also travels one window per loop, so a position
can buy distance either way.

The memory is computed here key by key, so that documents stay apart and any segment
can be left out. The numbers are those of the compressed form without InfiniAttention's
delta rule, and its price is what the compressed form costs. A training pass computes
every read for every position and masks what was not bought.
"""

import math
from typing import NamedTuple, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.attention.self_attention import SelfAttention
from praxis.ladders import Ladder

SEGMENT = 32
# Segments each exact rung adds.
STEPS = (1, 2, 4, 8)
_GROUP = {"group": "reach", "group_order": 47}


class Findings(NamedTuple):
    """What lies beyond the window, as parts of the window's softmax."""

    exact_log: Tensor  # [B, H, T], log-sum-exp of the segments read; -inf = none
    exact: Tensor  # [B, H, T, D], their mean value
    fuzzy_log: Tensor
    fuzzy: Tensor


def _masked_softmax(scores: Tensor, mask: Tensor) -> Tuple[Tensor, Tensor]:
    """Log-sum-exp and softmax over the last dim where ``mask``; -inf and 0 if empty."""
    some = mask.any(-1)
    # An empty row has no defined gradient, so it is scored flat and dropped.
    filled = scores.masked_fill(~mask, float("-inf"))
    filled = torch.where(some.unsqueeze(-1), filled, torch.zeros_like(filled))
    total = filled.logsumexp(-1).masked_fill(~some, float("-inf"))
    return total, filled.softmax(-1) * some.unsqueeze(-1)


class ReachAttention(Ladder, SelfAttention):
    """Windowed attention with a ladder of longer reads for sale."""

    ladder = "reach"
    rungs = 1 + len(STEPS)
    supports_bidirectional = False
    supports_cache = False

    metric_descriptions = {
        f"reach_share_{name}": {
            "description": (
                "Attention weight by where it lands, at positions with something "
                "beyond the window: the window, segments read word for word, the "
                "compressed memory, or nothing."
            ),
            "chart": {
                "title": "Reach: Where Attention Lands",
                "y_label": "share of weight",
                "y_scale": "linear",
                "order": i,
                "series_group": "reach_share",
                "series_label": label,
                **_GROUP,
            },
        }
        for i, (name, label) in enumerate(
            (
                ("window", "window"),
                ("exact", "older segments"),
                ("fuzzy", "compressed memory"),
                ("nothing", "nothing"),
            )
        )
    }
    metric_descriptions.update(
        {
            f"reach_lookup_{name}": {
                "description": (
                    "How often the segment the compressed memory points to first is "
                    "the one exact attention would weigh most, and the same for a "
                    "segment picked at random."
                ),
                "chart": {
                    "title": "Reach: Does the Fuzzy Cache Find the Page",
                    "y_label": "share of positions",
                    "y_scale": "linear",
                    "order": 10 + i,
                    "series_group": "reach_lookup",
                    "series_label": label,
                    **_GROUP,
                },
            }
            for i, (name, label) in enumerate((("hit", "memory"), ("chance", "chance")))
        }
    )

    def __init__(self, config, **kwargs) -> None:
        super().__init__(config, **kwargs)
        self.segment = self.window_size or SEGMENT
        # The segments are the window.
        self.window_size = None
        if self.staged or self.num_queries > 1:
            raise ValueError("reach attention takes one query per key head, no stages")
        if self.encoding.build_score_mod(1, torch.device("cpu"), ghost_offset=1):
            raise ValueError(
                "reach attention scores far keys in pieces, so it needs an encoding "
                f"that lives in the queries and keys (got {config.encoding!r})"
            )
        heads, width = self.num_heads, self.head_dim
        # A score and a value for each key of the window, 1.5 segments on average.
        self.standing_work = 2.0 * heads * width * 1.5 * self.segment
        self.log_fuzzy = nn.Parameter(torch.zeros(heads))
        self.ask_again = nn.Parameter(torch.zeros(heads, width, width))

    def extra_repr(self) -> str:
        return f"segment={self.segment}, rungs={self.rungs}"

    # --- what lies where ---------------------------------------------------------

    def _segments(self, length: int, device) -> Tensor:
        return torch.arange(length, device=device) // self.segment

    def _far(self, length: int, docs: Optional[Tensor], device) -> Tensor:
        """``[B or 1, T, T]``: keys beyond the window, in the reader's own document."""
        at = self._segments(length, device)
        far = (at.view(1, -1) <= at.view(-1, 1) - 2).unsqueeze(0)
        if docs is not None:
            docs = docs[:, :length]
            far = far & (docs.unsqueeze(2) == docs.unsqueeze(1))
        return far

    def _by_segment(self, x: Tensor) -> Tensor:
        """``[..., T]`` keys summed into ``[..., S]`` segments."""
        pad = -x.shape[-1] % self.segment
        return F.pad(x, (0, pad)).unflatten(-1, (-1, self.segment)).sum(-1)

    @torch.no_grad()
    def price_list(self, valid: Tensor, docs: Optional[Tensor]) -> Tensor:
        far = self._far(valid.shape[1], docs, valid.device)
        there = (self._by_segment(far.float()) > 0).sum(-1).expand(valid.shape).float()
        heads, width = self.num_heads, self.head_dim
        # The memory: one matrix per head, its normalizer, and a weight per segment.
        fuzzy = heads * (width * width + width) + there * heads * width
        costs = [fuzzy * (there > 0)]
        before = 0
        for step in STEPS:
            read = (there - before).clamp(0, step)
            again = heads * width * width * (read > 0)
            costs.append(read * self.segment * 2 * heads * width + again)
            before += step
        return torch.stack(costs, -1) * valid.unsqueeze(-1)

    # --- reading -----------------------------------------------------------------

    def _attend(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        block_ids: Optional[Tensor] = None,
        layout=None,
        scale: Optional[float] = None,
        with_ghost: Optional[bool] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        if layout is not None:
            raise ValueError("reach attention does not take a published layout")
        kind = v.dtype
        with torch.autocast(q.device.type, enabled=False):
            q, k, v = q.float(), k.float(), v.float()
            found = self._look_back(q, k, v, block_ids)
            return self._window(q, k, v, block_ids, found).to(kind), None

    def _look_back(
        self, q: Tensor, k: Tensor, v: Tensor, docs: Optional[Tensor]
    ) -> Optional[Findings]:
        batch, _, length, _ = q.shape
        if self.on_sale:
            bought, self.pending = self.pending, None
            if bought is None:
                return self.shelf
        else:
            bought = torch.full((batch, length), self.rungs, device=q.device)
        if self.limit is not None:
            bought = bought.clamp(max=self.limit)
        far = self._far(length, docs, q.device)
        if not bool((far.any(-1) & (bought > 0)).any()):
            return self.shelf
        found = self._read(q, k, v, far, bought)
        if not self.on_sale:
            return found
        renewed = bought > 0
        if self.shelf is not None and not bool(renewed.all()):
            old, take = self.shelf, renewed.unsqueeze(1)
            found = Findings(
                *(
                    torch.where(
                        take if new.dim() == 3 else take.unsqueeze(-1), new, was
                    )
                    for new, was in zip(found, (x.detach() for x in old))
                )
            )
        self.shelf = found
        return found

    def _read(
        self, q: Tensor, k: Tensor, v: Tensor, far: Tensor, bought: Tensor
    ) -> Findings:
        batch, heads, length, width = q.shape
        far = far.expand(batch, -1, -1)
        # The compressed memory, spelled out: what each older key weighs in it.
        kernel = (F.elu(q) + 1.0) @ (F.elu(k) + 1.0).transpose(-2, -1)  # [B, H, T, T]
        kernel = kernel * far.unsqueeze(1)
        with torch.no_grad():
            share = kernel / kernel.sum(-1, keepdim=True).clamp_min(1e-9)
            weight = self._by_segment(share.mean(1))  # [B, T, S]
            weight = weight.masked_fill(self._by_segment(far.float()) == 0, -1.0)
            rank = weight.argsort(dim=-1, descending=True, stable=True).argsort(-1)
            # The place in line of every key's segment: [B, T, T].
            place = rank.gather(
                -1,
                self._segments(length, q.device).expand(batch, length, -1),
            )
            record = self.training and bool((bought >= self.rungs).all())
            if record:
                self._look_up(q, k, far, weight)
        scale = 1.0 / math.sqrt(width)
        none = q.new_full((batch, heads, length), float("-inf"))
        exact_log, exact = none, torch.zeros_like(q)
        unread = far
        fuzzy_log, fuzzy = self._recall(kernel, unread & (bought > 0).unsqueeze(-1), v)
        before = 0
        for rung, step in enumerate(STEPS, start=2):
            page = far & (place >= before) & (place < before + step)
            page = page & (bought >= rung).unsqueeze(-1)
            before += step
            if not bool(page.any()):
                break
            _, so_far = self._blend(exact_log, exact, fuzzy_log, fuzzy)
            asks = q + torch.einsum("bhtd,hde->bhte", so_far, self.ask_again.float())
            scores = asks @ k.transpose(-2, -1) * scale
            log, mix = _masked_softmax(scores, page.unsqueeze(1))
            exact_log, exact = self._blend(exact_log, exact, log, mix @ v)
            unread = unread & ~page
            fuzzy_log, fuzzy = self._recall(
                kernel, unread & (bought > 0).unsqueeze(-1), v
            )
        return Findings(exact_log, exact, fuzzy_log, fuzzy)

    def _recall(self, kernel: Tensor, keys: Tensor, v: Tensor) -> Tuple[Tensor, Tensor]:
        """The memory of ``keys`` ``[B, T, T]``: its weight and what it says."""
        mass = kernel * keys.unsqueeze(1)
        value = (mass @ v) / mass.sum(-1, keepdim=True).clamp_min(1e-6)
        count = keys.sum(-1).unsqueeze(1).float()  # [B, 1, T]
        log = self.log_fuzzy.float().view(1, -1, 1) + count.clamp_min(1.0).log()
        return log.masked_fill(count == 0, float("-inf")), value

    @staticmethod
    def _blend(
        a_log: Tensor, a: Tensor, b_log: Tensor, b: Tensor
    ) -> Tuple[Tensor, Tensor]:
        """Two parts of one softmax as one part; empty where both are."""
        logs = torch.stack([a_log, b_log], -1)
        total, share = _masked_softmax(logs, logs > float("-inf"))
        return total, share[..., :1] * a + share[..., 1:] * b

    def _window(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        docs: Optional[Tensor],
        found: Optional[Findings],
    ) -> Tensor:
        """Ghostmax over the reader's segment, the one before it, and ``found``."""
        batch, heads, length, width = q.shape
        size = self.segment
        pad = -length % size
        count = (length + pad) // size

        def cut(x: Tensor) -> Tensor:
            return F.pad(x, (0, 0, 0, pad)).view(batch, heads, count, size, -1)

        def with_previous(x: Tensor) -> Tensor:
            return torch.cat([F.pad(x, (0, 0, 0, 0, 1, 0))[:, :, :-1], x], dim=3)

        scores = cut(q) @ with_previous(cut(k)).transpose(-2, -1) / math.sqrt(width)
        at = torch.arange(count * size, device=q.device).view(count, size)
        key_at = torch.cat([at - size, at], dim=1)  # [S, 2W], below 0 = before the text
        near = (key_at.unsqueeze(1) <= at.unsqueeze(2)) & (key_at >= 0).unsqueeze(1)
        near = near.unsqueeze(0)  # [1, S, W, 2W]
        if docs is not None:
            docs = F.pad(docs[:, :length], (0, pad), value=-1)
            mine = docs[:, at]  # [B, S, W]
            theirs = docs[:, key_at.clamp_min(0)]
            near = near & (mine.unsqueeze(3) == theirs.unsqueeze(2))
        scores = scores.masked_fill(~near.unsqueeze(1), float("-inf"))
        nothing = torch.zeros_like(scores[..., :1])
        parts = [nothing]
        if found is not None:
            parts += [
                cut(log.unsqueeze(-1)) for log in (found.exact_log, found.fuzzy_log)
            ]
        weights = torch.cat([*parts, scores], -1).softmax(-1)
        if self.training and self.dropout_p > 0:
            weights = F.dropout(weights, p=self.dropout_p)
        out = weights[..., len(parts) :] @ with_previous(cut(v))
        if found is not None:
            out = out + weights[..., 1:2] * cut(found.exact)
            out = out + weights[..., 2:3] * cut(found.fuzzy)
            if self.training and torch.is_grad_enabled():
                self._landed(weights, found)
        return out.flatten(2, 3)[:, :, :length]

    # --- readings ----------------------------------------------------------------

    @torch.no_grad()
    def _landed(self, weights: Tensor, found: Findings) -> None:
        shares = weights.detach().flatten(2, 3)[:, :, : found.exact_log.shape[2]]
        there = (found.exact_log > float("-inf")) | (found.fuzzy_log > float("-inf"))
        count = there.sum().clamp_min(1)
        self._shares = torch.stack(
            [
                (part * there).sum() / count
                for part in (
                    shares[..., 3:].sum(-1),
                    shares[..., 1],
                    shares[..., 2],
                    shares[..., 0],
                )
            ]
        )

    @torch.no_grad()
    def _look_up(self, q: Tensor, k: Tensor, far: Tensor, weight: Tensor) -> None:
        """Whether the segment the memory weighs most is the one attention would."""
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        scores = scores.masked_fill(~far.unsqueeze(1), float("-inf"))
        ghost = F.pad(scores, (1, 0))
        mass = self._by_segment(ghost.softmax(-1)[..., 1:].mean(1))  # [B, T, S]
        choices = (weight >= 0).sum(-1)
        asked = choices >= 2
        count = asked.sum().clamp_min(1)
        hit = (mass.argmax(-1) == weight.argmax(-1)) & asked
        self._lookup = torch.stack(
            [hit.sum() / count, (asked / choices.clamp_min(1)).sum() / count]
        )

    def training_metrics(self) -> dict:
        out = super().training_metrics()
        shares = getattr(self, "_shares", None)
        if shares is not None:
            names = ("window", "exact", "fuzzy", "nothing")
            out.update(zip((f"reach_share_{n}" for n in names), shares.tolist()))
        lookup = getattr(self, "_lookup", None)
        if lookup is not None:
            names = ("hit", "chance")
            out.update(zip((f"reach_lookup_{n}" for n in names), lookup.tolist()))
        return out
