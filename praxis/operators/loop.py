"""A loop between the model, which is continuous, and exact computation, which is not.

Each position holds a stack: the last few whole numbers it has read
(praxis/operators/numbers.py). Then, ``steps`` times:

1. The model picks an operator from its state. The pick is the largest of a
   softmax, so a discrete choice goes in.
2. The operator replaces the last two numbers with its exact result
   (praxis/operators/table.py). Nothing here has a weight or a gradient.
3. The digits of the result come back and join the state the next pick reads.

The stack changes at every step; the operators never do. After the last step the
digits of the number on top return to the model through one map that starts at
zero. When the position is in the middle of writing a number, a result that begins
with the digits already written returns only the rest of them, and any other
result returns none.

Only the picks are trained. In the backward pass every alternative is computed: for
each step and each operator, the chain with that one pick swapped and the others
held. With ``w`` the softmax and ``F`` the digits each swap ends in, the gradient is
that of::

    digits returned = F_chosen + sum_{step, op} (w - stop_gradient(w)) F_{step, op}

whose value is ``F_chosen`` alone. Each operator is credited with how much its
result would have helped: the marginal value of changing one pick, with no
sampling. The weights are multipliers on stored results, and no gradient enters the
computation itself.

That credit arrives through the model's own use of the digits, which at the start
means nothing. So training has a second, direct teacher (``hindsight``): where the
text goes on to spell a number, every swap is checked against it, and the softmax is
pulled toward the operators whose chain ends there. The number is read ahead of the
position for this loss alone; the picks and the returned digits never see it.

The softmax is over cosines, so no operator's share can fall
far enough to lose its gradient; how sharp it is never shows in the value.

Every chain is worked out once per forward, for each distinct stack in the batch,
and the solve looks results up. The stack starts again from the text at every loop,
so the module is one fixed function of the state. It is a step function where a pick
changes, so a solve can sit on an edge between two picks; ``flips`` reads how often.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.operators.numbers import Numbers, read_numbers
from praxis.operators.table import DIGITS, LIMIT, OPERATORS, UNARY

# Each digit place is one of ten digits or blank, plus four flags: the result agrees
# with what is already written, it is negative, a number remains below it, a number is
# being written.
FEATURES = DIGITS * 11 + 4
# The softmax runs over SHARPNESS times a cosine, so no two operators' shares differ
# by more than e^4.
SHARPNESS = 2.0


class _Credit(torch.autograd.Function):
    """Returns ``returned`` unchanged. Backward, it credits each pick's softmax
    weight with what that swap would have returned. The swaps are computed here,
    so a solve pays for them only at the loop that trains."""

    @staticmethod
    def forward(ctx, returned: Tensor, weights: Tensor, swaps) -> Tensor:
        ctx.swaps = swaps
        return returned.view_as(returned)

    @staticmethod
    def backward(ctx, gradient: Tensor):
        features = ctx.swaps().to(gradient.dtype)  # [A, steps, operators, FEATURES]
        return gradient, torch.einsum("af,asof->aso", gradient, features), None


def _rms(x: Tensor) -> Tensor:
    return x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


class OperatorLoop(nn.Module):
    """Exact operators on the numbers in the text, chosen by the model.

    Args:
        config: model config; reads ``hidden_size`` and ``byte_offset``.
        operators: names from ``praxis.operators.table.OPERATORS``.
        steps: picks per call; the stack holds one number more.
    """

    def __init__(self, config: Any, operators: Sequence[str], steps: int = 3) -> None:
        super().__init__()
        unknown = [name for name in operators if name not in OPERATORS]
        if unknown or not operators or operators[0] != "keep":
            raise ValueError(
                f"operators must start with 'keep' and come from {sorted(OPERATORS)}, "
                f"got {tuple(operators)}"
            )
        dim = config.hidden_size
        self.dim, self.steps = dim, steps
        self.names = tuple(operators)
        self.byte_offset = config.byte_offset
        self.idle = self.names.index("keep")
        self.ask = nn.Linear(dim, len(self.names), bias=False)
        self.hear = nn.Linear(FEATURES, dim, bias=False)
        self.tell = nn.Linear(FEATURES, dim, bias=False)
        nn.init.zeros_(self.tell.weight)
        # Probes: ``off`` drops the read; ``idling`` makes every pick ``keep``, so
        # the last number still returns and nothing is computed.
        self.off = False
        self.idling = False
        self._numbers: Optional[Numbers] = None
        self._chains: Optional[Tuple[Tensor, Tensor]] = None
        self._picks: List[Tensor] = []
        self._exit: Optional[Tuple[Tensor, ...]] = None
        self._weights: Optional[Tensor] = None  # [A, steps, operators], last loop
        self._readings: Dict[str, float] = {}

    def extra_repr(self) -> str:
        return f"operators={list(self.names)}, steps={self.steps}"

    @torch.compiler.disable
    def begin(
        self, input_ids: Tensor, ends: Tensor, block_ids: Optional[Tensor] = None
    ) -> None:
        """Read this forward's numbers; ``ends`` [B, P] is the last token each
        position has read."""
        self._picks, self._exit, self._weights = [], None, None
        self._numbers = read_numbers(
            input_ids,
            ends,
            block_ids,
            self.byte_offset,
            self.steps + 1,
            targets=self.training,
        )
        if self._numbers is not None:
            self._chains = self._work_out(self._numbers)

    def release(self) -> None:
        """Drop the forward's numbers; keep the trained solve's readings."""
        if self._exit is not None:
            self._readings = self._summarize()
        self._numbers = self._chains = self._exit = self._weights = None
        self._picks = []

    # --- the exact side ----------------------------------------------------------

    @torch.no_grad()
    def _work_out(self, numbers: Numbers) -> Tuple[Tensor, Tensor]:
        """Every chain on every distinct stack: the number on top after it, and how
        many numbers it has used up, both ``[U, nodes]``. The chains of ``k`` picks
        follow those of ``k - 1``, in base-``operators`` order.

        An operator that cannot apply (no number left below, a division by zero, a
        result too long) leaves the stack as it was. If it spoiled the chain
        instead, one pick too many would spoil every swap of the chain as well, and
        the picks would get no gradient to leave by."""
        held, depth = numbers.values, numbers.depth.unsqueeze(1)
        tops, used = [held[:, :1]], [torch.ones_like(held[:, :1])]
        for _ in range(self.steps):
            top, below = tops[-1], used[-1]
            head = held.gather(1, below.clamp_max(held.shape[1] - 1))
            next_top, next_used = [], []
            for name in self.names:
                value, fine = OPERATORS[name](head, top)
                fine = fine & (value.abs() < LIMIT)
                if name not in UNARY:
                    fine = fine & (below < depth)
                next_top.append(torch.where(fine, value, top))
                next_used.append(below + fine.long() if name not in UNARY else below)
            tops.append(torch.stack(next_top, -1).flatten(1))
            used.append(torch.stack(next_used, -1).flatten(1))
        return torch.cat(tops, 1), torch.cat(used, 1)

    def _look_up(self, node: Tensor) -> Tuple[Tensor, Tensor]:
        """Top and used-up count at ``node`` [A, ...], each position in its stack."""
        top, used = self._chains
        stack = self._numbers.stack.view(-1, *[1] * (node.dim() - 1))
        return top[stack, node], used[stack, node]

    def _node(self, picks: Tensor) -> Tensor:
        """The place of the chain ``picks`` [..., k] in the table."""
        options, node = len(self.names), torch.zeros_like(picks[..., 0])
        for step in range(picks.shape[-1]):
            node = node * options + 1 + picks[..., step]
        return node

    def _features(self, value: Tensor, below: Tensor, written: Tensor) -> Tensor:
        """The digits still to be written, as ``[..., FEATURES]``."""
        places = 10 ** torch.arange(DIGITS - 1, -1, -1, device=value.device)
        size = value.abs().unsqueeze(-1)
        digits = (size // places) % 10  # leading zeros included
        length = (size >= places).sum(-1).clamp_min(1)
        shape = (written.shape[0], *[1] * (value.dim() - 1), DIGITS)
        prefix = written.view(shape)
        count = (prefix >= 0).sum(-1)
        place = torch.arange(DIGITS, device=value.device)
        # Line the digits up from the front, then drop the ones already written.
        at = place + (DIGITS - length).unsqueeze(-1)
        front = torch.where(
            place < length.unsqueeze(-1),
            digits.gather(-1, at.clamp_max(DIGITS - 1)),
            torch.full_like(digits, -1),
        )
        agrees = ((front == prefix) | (prefix < 0)).all(-1) & ~(
            (value < 0) & (count > 0)
        )
        at = place + count.unsqueeze(-1)
        rest = torch.where(
            at < DIGITS,
            front.gather(-1, at.clamp_max(DIGITS - 1).expand_as(front)),
            torch.full_like(front, -1),
        )
        rest = torch.where(agrees.unsqueeze(-1), rest, torch.full_like(rest, -1))
        onehot = F.one_hot(rest + 1, 11).flatten(-2)
        depth = self._numbers.depth[self._numbers.stack]
        deeper = below < depth.view(-1, *[1] * (value.dim() - 1))
        flags = torch.stack(
            [agrees, agrees & (value < 0), deeper, (count > 0).expand_as(agrees)],
            dim=-1,
        )
        return torch.cat([onehot.to(torch.float32), flags.to(torch.float32)], dim=-1)

    @torch.no_grad()
    def _swaps(self, picks: Tensor) -> Tuple[Tensor, Tensor]:
        """Every chain that differs from ``picks`` [A, steps] in one pick: the
        number each ends in, ``[A, steps, operators]``, and how much of the stack
        it used."""
        options = len(self.names)
        swapped = picks.view(-1, 1, 1, self.steps).repeat(1, self.steps, options, 1)
        steps = torch.arange(self.steps, device=picks.device)
        swapped[:, steps, :, steps] = torch.arange(options, device=picks.device)
        return self._look_up(self._node(swapped))

    # --- the loop ----------------------------------------------------------------

    @torch.compiler.disable
    def forward(self, hidden_states: Tensor) -> Tensor:
        numbers = self._numbers
        if numbers is None or self.off:
            return hidden_states
        rows, places = numbers.index.unbind(-1)
        state = hidden_states[rows, places]
        dtype = self.ask.weight.dtype
        options = F.normalize(self.ask.weight, dim=-1)
        question = state.to(dtype)
        question = question / _rms(question)
        weights, picks = [], []
        node = torch.zeros_like(rows)
        for _ in range(self.steps):
            scores = SHARPNESS * F.normalize(question, dim=-1) @ options.t()
            pick = scores.argmax(-1)
            if self.idling:
                pick = torch.full_like(pick, self.idle)
            weights.append(scores.softmax(-1))
            picks.append(pick)
            node = node * len(self.names) + 1 + pick
            top, used = self._look_up(node)
            seen = self._features(top, used, numbers.written)
            question = question + self.hear(seen.to(dtype))
        picks = torch.stack(picks, 1)  # [A, steps]
        returned = seen.to(dtype)
        if torch.is_grad_enabled() and not self.idling:
            # Held by the closure: release() drops the forward's numbers before
            # the backward pass runs.
            held, chains = numbers, self._chains

            def swaps() -> Tensor:
                before = self._numbers, self._chains
                self._numbers, self._chains = held, chains
                try:
                    return self._features(*self._swaps(picks), held.written)
                finally:
                    self._numbers, self._chains = before

            returned = _Credit.apply(returned, torch.stack(weights, 1), swaps)
        shift = self.tell(returned).to(hidden_states.dtype)
        if self.training and torch.is_grad_enabled():
            self._picks = [*self._picks[-1:], picks]  # this loop and the last
            norm = state.detach().float().norm().clamp_min(1e-12)
            size = shift.detach().float().norm() / norm
            self._exit = (top, size)
            self._weights = torch.stack(weights, 1)
        return hidden_states.index_put((rows, places), shift, accumulate=True)

    @torch.compiler.disable
    def hindsight(self, positions: int) -> Optional[Tensor]:
        """The picks' own loss at the trained solve's exit, averaged over all
        ``positions`` so it weighs what its share of the text weighs.

        At each step, the cross-entropy of landing on any operator whose chain, with
        the other picks held, ends in the number the text goes on to spell. A step no
        operator can save is left out."""
        if self._weights is None or self.idling:
            return None
        goal = self._numbers.target.view(-1, 1, 1)
        swaps, _ = self._swaps(self._picks[-1])
        good = (swaps == goal) & (goal >= 0)
        share = (self._weights * good).sum(-1)
        saved = good.any(-1)
        loss = -torch.where(saved, share, torch.ones_like(share)).log()
        return loss.sum() / (self.steps * max(positions, 1))

    @torch.compiler.disable
    @torch.no_grad()
    def _summarize(self) -> Dict[str, float]:
        """The exit loop's picks, and how often they end in the number the text
        goes on to spell."""
        top, size = self._exit
        numbers, picks = self._numbers, self._picks[-1]
        swaps, _ = self._swaps(picks)
        share = F.one_hot(picks, len(self.names)).float().mean((0, 1))
        readings = {f"pick_{name}": share[i] for i, name in enumerate(self.names)}
        readings["read_size"] = size
        if len(self._picks) > 1:
            readings["flips"] = (picks != self._picks[-2]).any(-1).float().mean()
        asked = numbers.target >= 0
        count = asked.float().sum()
        goal = numbers.target
        hits = {
            "answer_right": top == goal,
            "answer_copied": numbers.values[numbers.stack, 0] == goal,
            "answer_reachable": (swaps == goal.view(-1, 1, 1)).flatten(1).any(-1),
        }
        if count > 0:
            for name, hit in hits.items():
                readings[name] = (hit & asked).float().sum() / count
        keys = list(readings)
        return dict(
            zip(keys, torch.stack([readings[k].float() for k in keys]).tolist())
        )

    def get_metrics(self) -> Dict[str, float]:
        return {f"operators/{key}": value for key, value in self._readings.items()}
