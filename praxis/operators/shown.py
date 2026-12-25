"""Every operator's result, shown to the model at once.

Each position holds the last two whole numbers it has read
(praxis/operators/numbers.py). Every operator in the profile is applied to them,
exactly (praxis/operators/table.py), and the model reads the results the way
attention reads keys::

    key_o   = E_o + K digits(o(head, tail))           one per operator
    w       = softmax_o(q(state) . key_o / sqrt(d))   per head
    state  <- state + T [sum_o w_o digits(o(head, tail))]_heads

``T`` starts at zero. Nothing is picked, so the read trains by its ordinary
gradient, and the right answer is always among the results whenever one operator
gives it. The results depend on the text alone and are worked out once per
forward. A key sees its operator's digits, so a position writing a number can
prefer the results that agree with what it has written.

Against :class:`praxis.operators.loop.OperatorLoop` this gives up chains of
operators for a choice that is never discrete.
"""

import math
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.operators.loop import FEATURES, OperatorLoop, _rms

# Width of a key in each head.
KEY = 64
# Positions with their own operator drawn at init, for the ``drawing`` probe.
DRAWN = 4096


class ShownOperators(OperatorLoop):
    """Exact operators on the last two numbers in the text, all shown at once.

    Args:
        config: model config; reads ``hidden_size`` and ``byte_offset``.
        operators: names from ``praxis.operators.table.OPERATORS``.
        heads: separate reads over the results.
    """

    def __init__(self, config: Any, operators: Sequence[str], heads: int = 4) -> None:
        super().__init__(config, operators, steps=1)
        # The parent's picking maps have nothing to do here.
        del self.ask, self.hear, self.tell
        self.heads = heads
        count = len(self.names)
        self.query = nn.Linear(self.dim, heads * KEY, bias=False)
        self.key = nn.Linear(FEATURES, heads * KEY, bias=False)
        self.operator = nn.Parameter(torch.randn(count, heads * KEY) / math.sqrt(KEY))
        self.tell = nn.Linear(heads * FEATURES, self.dim, bias=False)
        nn.init.zeros_(self.tell.weight)
        draw = torch.Generator().manual_seed(0x0D1CE)
        self.register_buffer(
            "drawn", torch.randint(count, (DRAWN,), generator=draw), persistent=False
        )
        # Probe: ``drawing`` gives each position the one operator drawn for it at init.
        self.drawing = False
        self._shown: Optional[Tensor] = None
        self._results: Optional[Tensor] = None

    def extra_repr(self) -> str:
        return f"operators={list(self.names)}, heads={self.heads}"

    @torch.compiler.disable
    def begin(
        self, input_ids: Tensor, ends: Tensor, block_ids: Optional[Tensor] = None
    ) -> None:
        super().begin(input_ids, ends, block_ids)
        self._shown = self._results = None
        if self._numbers is not None:
            with torch.no_grad():
                top, used = self._look_up(
                    torch.arange(1, 1 + len(self.names), device=ends.device).unsqueeze(
                        0
                    )
                )
                self._results = top  # [A, operators]
                self._shown = self._features(top, used, self._numbers.written)

    def release(self) -> None:
        super().release()
        self._shown = self._results = None

    def _shares(self, state: Tensor, places: Tensor) -> Tensor:
        """Each head's share of each result, ``[A, heads, operators]``."""
        count = len(self.names)
        if self.idling or self.drawing:
            chosen = (
                torch.full_like(places, self.idle)
                if self.idling
                else self.drawn[places % DRAWN]
            )
            share = F.one_hot(chosen, count).to(state.dtype)
            return share.unsqueeze(1).expand(-1, self.heads, -1)
        dtype = self.query.weight.dtype
        question = self.query((state / _rms(state)).to(dtype))
        question = question.view(-1, self.heads, KEY)
        keys = self.key(self._shown.to(dtype)) + self.operator
        keys = keys.view(-1, count, self.heads, KEY)
        scores = torch.einsum("ahk,aohk->aho", question, keys) / math.sqrt(KEY)
        return scores.float().softmax(-1).to(dtype)

    @torch.compiler.disable
    def forward(self, hidden_states: Tensor) -> Tensor:
        numbers = self._numbers
        if numbers is None or self.off:
            return hidden_states
        rows, places = numbers.index.unbind(-1)
        state = hidden_states[rows, places]
        weights = self._shares(state, places)
        shown = self._shown.to(weights.dtype)
        read = torch.einsum("aho,aof->ahf", weights, shown).flatten(1)
        shift = self.tell(read.to(self.tell.weight.dtype)).to(hidden_states.dtype)
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                norm = state.detach().float().norm().clamp_min(1e-12)
                size = shift.detach().float().norm() / norm
                self._exit = (weights.detach().float().mean(1), size)
        return hidden_states.index_put((rows, places), shift, accumulate=True)

    @torch.compiler.disable
    def hindsight(self, positions: int) -> Optional[Tensor]:
        """Nothing is picked, so there is nothing for a second teacher to pull."""
        return None

    @torch.compiler.disable
    @torch.no_grad()
    def _summarize(self) -> Dict[str, float]:
        """How the exit loop shares its read among the results, and how often the
        result it leans on most is the number the text goes on to spell."""
        share, size = self._exit
        numbers, results = self._numbers, self._results
        readings = {
            f"pick_{name}": share[:, i].mean() for i, name in enumerate(self.names)
        }
        readings["read_size"] = size
        asked = numbers.target >= 0
        count = asked.float().sum()
        goal = numbers.target
        leaned = results.gather(1, share.argmax(-1, keepdim=True)).squeeze(1)
        hits = {
            "answer_right": leaned == goal,
            "answer_copied": numbers.values[numbers.stack, 0] == goal,
            "answer_reachable": (results == goal.unsqueeze(-1)).any(-1),
        }
        if count > 0:
            for name, hit in hits.items():
                readings[name] = (hit & asked).float().sum() / count
        keys = list(readings)
        return dict(
            zip(keys, torch.stack([readings[k].float() for k in keys]).tolist())
        )
