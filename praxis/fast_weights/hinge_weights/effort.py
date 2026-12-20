"""Effort: how much computation each position may buy, priced by support vectors.

Two kinds of depth are for sale. One loop of the solve is one unit of thought: every
position gets the first two, and after loops 2, 4, 8 and 16 the next block, as long as
everything so far, is for sale. A position that does not buy stops there. At the same
moments it can climb the *ladders* (praxis/ladders.py) the layers put up, each a piece
of extra work in steps: reach attention sells longer reads (praxis/attention/reach.py).
Everything costs the same currency, loops, by the multiplications it takes.

**Receipts.** Half of the trained solves run in full and buy everything. The model is
then graded on one document at each sale and at the end, so it is known what every
block of loops bought at every position, in bits. It also tries the next loop with 0, 1,
2, .. rungs of one ladder at one sale, taking turns over ladders and sales, which says
what every rung buys. The support vectors that document leaves in the cache
(praxis/fast_weights/hinge_weights/cache.py) keep these numbers as receipts, one :class:`Ledger` per
kind of work, with a mark: the state they were in, how far the last loop had moved it,
and what the enclave said of it.

**Bids.** A position at sale ``j`` with mark ``f`` expects of a purchase ``i``::

    g_{j,i} = w_0 mean_{j,i} + sum_m w_m receipt_{m,i}
    w_m ~ exp(scale cos(L f, L mark_{m,j})) / error_m

``error_m`` is how far vector ``m``'s receipts have been from what the positions that
consulted it went on to gain, so a vector whose forecasts come true counts for more.
``w_0``, the say of the plain mean, ``L`` and the scale train on the squared error of
the forecast alone. That loss stops at this module: the model cannot earn compute by
inflating a bid. A position bids its best average over the steps ahead,
``max_h (g_i + .. + g_h) / (cost i to h)``, so a useful step behind a useless one can
still be reached.

**Price.** What is set is a budget, the mean loops a position may use. The price of a
loop, in bits, is the one at which the bids of a full solve, for loops and rungs alike,
would spend exactly that: the multiplier of the budget, a shadow price. It is found by
sorting, so it has no step size. If the bids do not reach the budget the price is 0 and
the rest is left unspent. Each level of ``EFFORT`` has its own running price.

**Closing.** Positions that stopped hold their state while the others go on, still
read by them. When nobody is buying, one last loop is run by every position together.
It carries the gradient and gives the answer. Training cycles through the levels, so
one model can be run at any of them (``level``, outside training). In generation only
the tip has to answer, so the solve ends when the tip stops buying.

**Thought.** Each purchase of loops writes one new support vector for that position:
its state, the correction the cache says such a state needs (the settled side of an
exchange), its last move and its bids. Every later loop reads the position's own chain
of them through a map that starts at zero. The position asks once per purchase, so
between purchases the read is a constant and the solve can settle. The loss on the text
trains how the chain is read.

The choice to buy has no gradient. It depends on the position's own state and on
the past, so it is causal. Only the moment of the closing loop is shared, as the length
of a solve always was.
"""

import math
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.fast_weights.base import DECAY
from praxis.fast_weights.hinge_weights.cache import LENGTH, SupportCache, _unit_rms
from praxis.ladders import by_name, ladders

# Share of the loop budget a position may use on average, per level.
EFFORT = {"low": 1 / 8, "medium": 1 / 4, "high": 1 / 2, "max": 1.0}
PRICED = tuple(name for name, share in EFFORT.items() if share < 1.0)
DEFAULT = "high"
# The levels training cycles through, one per forward. Only "max" yields receipts.
CYCLE = ("max", "high", "max", "medium", "max", "low")
# Loops every position gets before anything is for sale.
FREE = 2
# Width marks are compared in.
WIDTH = 64
# Standard deviations at which a gain is clipped: one lucky patch is not a rule.
CLIP = 4.0
# The squared error two unrelated receipts have, in variances: where a ledger starts.
UNRELATED = 2.0


def sale_points(max_loops: int) -> List[int]:
    """The loops after which a block is for sale: 2, 4, 8, ... below the budget."""
    points, at = [], FREE
    while at < max_loops:
        points.append(at)
        at *= 2
    return points


def best_rate(gains: Tensor, cost: Tensor, first: int) -> Tensor:
    """The best average gain per loop over any run of blocks from ``first`` on."""
    return (gains[..., first:].cumsum(-1) / cost[first:].cumsum(0)).amax(-1)


def is_lazy(parameter: Tensor) -> bool:
    return isinstance(parameter, nn.parameter.UninitializedTensorMixin)


def rung_bids(gains: Tensor, cost: Tensor) -> Tensor:
    """The best average gain per loop over any run of rungs from each one on, where
    every position has its own ``cost``. 0 for a rung with nothing to do."""
    gains = gains * (cost > 0)
    bids = []
    for first in range(cost.shape[-1]):
        total = cost[..., first:].cumsum(-1)
        rate = gains[..., first:].cumsum(-1) / total.clamp_min(1e-12)
        best = rate.amax(-1)
        bids.append(torch.where(cost[..., first] > 0, best, torch.zeros_like(best)))
    return torch.stack(bids, -1)


def clearing_price(bids: Tensor, cost: Tensor, loops: float) -> Tensor:
    """The price at which ``bids`` ``[N, J]`` spend ``loops`` per position on average.

    ``bids`` never increase along a chain of purchases that need each other."""
    cost = cost.expand_as(bids).flatten()
    order = bids.flatten().sort(descending=True)
    spent = cost[order.indices].cumsum(0) / max(bids.shape[0], 1)
    over = spent > loops
    if not bool(over.any()):
        return bids.new_zeros(())
    return order.values[over.float().argmax()].clamp_min(0.0)


class Ledger(nn.Module):
    """What each stored vector once gained from one kind of work, and the forecast
    made from it.

    Args:
        cache: the support vectors that keep the receipts. Not owned here.
        points: sales in a solve.
        goods: purchases the work comes in.
        width: size of a mark.
        tapered: whether a purchase is gone once its sale has passed.
    """

    def __init__(
        self, cache: SupportCache, points: int, goods: int, width: int, tapered: bool
    ) -> None:
        super().__init__()
        self._cache = [cache]  # in a list, so it is not registered twice
        self.points, self.goods, self.tapered = points, goods, tapered
        sets = cache.sets
        # Per stored vector: bits each purchase bought, its mark at each sale, and the
        # running error of its forecasts with the weight behind it.
        self.register_buffer("receipts", torch.zeros(sets, LENGTH, goods))
        self.register_buffer("marks", torch.zeros(sets, LENGTH, points, width))
        self.register_buffer("known", torch.zeros(sets, points, dtype=torch.bool))
        self.register_buffer("error", torch.full((sets, LENGTH), UNRELATED))
        self.register_buffer("consulted", torch.ones(sets, LENGTH))
        self.register_buffer("gain_mean", torch.zeros(points, goods))
        self.register_buffer("gain_square", torch.zeros(points, goods))
        self.register_buffer("updates", torch.zeros(points))
        self.look = nn.Linear(width, WIDTH, bias=False)
        self.log_scale = nn.Parameter(torch.zeros(1))
        self.log_plain = nn.Parameter(torch.zeros(1))
        # The control: the same forecast from the mark alone, without the cache.
        self.alone = nn.ModuleList([nn.Linear(width, goods) for _ in range(points)])
        for line in self.alone:
            nn.init.zeros_(line.weight)
            nn.init.zeros_(line.bias)

    def extra_repr(self) -> str:
        return f"points={self.points}, goods={self.goods}, tapered={self.tapered}"

    def spread(self, point: int) -> Tensor:
        """Standard deviation of each purchase's gain, 1 before any was seen."""
        square, mean = self.gain_square[point], self.gain_mean[point]
        variance = (square - mean.square()).float()
        return torch.where(
            self.updates[point] > 0,
            variance.clamp_min(1e-12).sqrt(),
            torch.ones_like(variance),
        )

    def clipped(self, gains: Tensor, point: int) -> Tensor:
        mean, limit = self.gain_mean[point].float(), CLIP * self.spread(point)
        return torch.minimum(torch.maximum(gains.float(), mean - limit), mean + limit)

    def forecast(self, mark: Tensor, point: int) -> Tuple[Tensor, Tensor]:
        """Bits each purchase is expected to bring ``[..., G]``, and the weight on
        every stored vector ``[..., K * L]``."""
        cache = self._cache[0]
        live = torch.arange(LENGTH, device=mark.device) < cache.length.view(-1, 1)
        live = (live & self.known[:, point].view(-1, 1)).flatten()
        dtype = self.look.weight.dtype
        asks = F.normalize(self.look(mark.to(dtype)), dim=-1)
        # A copy: a new set is written before this forward's backward pass runs.
        marks = self.marks[:, :, point].flatten(0, 1).to(dtype, copy=True)
        keys = F.normalize(self.look(marks), dim=-1)
        scores = (self.log_scale.exp() * asks @ keys.t()).float()
        scores = scores - (self.error.flatten() / UNRELATED).clamp_min(1e-3).log()
        scores = scores.masked_fill(~live, float("-inf"))
        # The plain mean starts with as much say as all the vectors together. They are
        # hard cases, and what helped them need not help an ordinary position.
        plain = self.log_plain.float() + live.sum().clamp_min(1).float().log()
        weight = torch.cat([scores, plain.expand_as(scores[..., :1])], -1).softmax(-1)
        weight, rest = weight[..., :-1], weight[..., -1:]
        receipts = self.clipped(self.receipts.flatten(0, 1), point)
        mean = self.gain_mean[point].float().clone()
        return weight @ receipts + rest * mean, weight

    def learn(
        self, marks: Dict[int, Tensor], gains: Tensor
    ) -> Tuple[Optional[Tensor], Dict[str, float]]:
        """Score the forecasts ``marks`` (by sale) led to against ``gains`` ``[N, G]``,
        and the vectors behind them."""
        losses: List[Tensor] = []
        errors = torch.zeros(3, device=gains.device)  # cache, alone, the mean
        owed = torch.zeros_like(self.error).flatten().float()
        share = torch.zeros_like(owed)
        consulted = []
        for point, mark in marks.items():
            if not self.updates[point] > 0:
                continue
            spread, mean = self.spread(point), self.gain_mean[point].float().clone()
            receipts = self.clipped(self.receipts.flatten(0, 1), point)
            ahead = slice(point if self.tapered else 0, None)
            target = self.clipped(gains, point)[:, ahead]
            forecast, weight = self.forecast(mark, point)
            guess = self.alone[point](mark.to(self.look.weight.dtype)).float()
            guess = mean + spread * guess
            unit = spread[ahead]
            by_cache = ((forecast[:, ahead] - target) / unit).square()
            by_itself = ((guess[:, ahead] - target) / unit).square()
            losses.append(by_cache.mean() + by_itself.mean())
            with torch.no_grad():
                flat = ((mean[ahead] - target) / unit).square()
                errors += torch.stack([by_cache.sum(), by_itself.sum(), flat.sum()])
                weight = weight.detach()
                # [N, M]: the mean squared miss of each vector for each position.
                miss = torch.cdist(target / unit, receipts[:, ahead] / unit).square()
                owed += (weight * miss / target.shape[-1]).sum(0)
                share += weight.sum(0)
                consulted.append(torch.special.entr(weight).sum(-1).exp().mean())
        if not losses:
            return None, {}
        with torch.no_grad():
            before = self.consulted.flatten().float()
            total = before + share
            error = (self.error.flatten().float() * before + owed) / total
            self.error.copy_(error.view_as(self.error))
            self.consulted.copy_(total.view_as(self.consulted))
            readings = dict(
                zip(("error_cache", "error_alone", "error_mean"), errors.tolist())
            )
            readings["consulted"] = float(torch.stack(consulted).mean())
        loss = torch.stack(losses).mean()
        return loss - loss.detach(), readings

    @torch.no_grad()
    def remember(
        self,
        slot: int,
        places: Tensor,
        marks: Dict[int, Tensor],
        gains: Tensor,
        paid: Tensor,
    ) -> None:
        """Move the running statistics, and hand the newest set its receipts."""
        seen = gains[paid]
        # A block of loops is the same block whichever sale looks ahead to it. A rung
        # is worth what it was worth at its own sale.
        moved = range(self.points) if self.tapered else marks
        for point in moved:
            rate = max(1 - DECAY, 1.0 / (float(self.updates[point]) + 1.0))
            self.gain_mean[point].lerp_(seen.mean(0).to(self.gain_mean), rate)
            square = seen.square().mean(0).to(self.gain_square)
            self.gain_square[point].lerp_(square, rate)
            self.updates[point] += 1
        count, mean = len(places), self.gain_mean[next(iter(moved))]
        own = torch.where(paid.unsqueeze(-1), gains, mean.to(gains))
        self.receipts[slot] = 0.0
        self.receipts[slot, :count] = own[places].to(self.receipts)
        self.marks[slot] = 0.0
        self.known[slot] = False
        for point, mark in marks.items():
            self.marks[slot, :count, point] = mark[places].to(self.marks)
            self.known[slot, point] = True
        self.error[slot] = UNRELATED
        self.consulted[slot] = 1.0

    @torch.no_grad()
    def forget(self, slot: int) -> None:
        """The set in ``slot`` was replaced by one that has no receipts here."""
        self.known[slot] = False


class Effort(nn.Module):
    """Sells the loops of a solve, and the ladders of its layers, to its positions.

    Args:
        cache: the support vectors that keep the receipts. Not owned here.
        max_loops: the solve's loop budget.
        layers: the layers one loop runs; their ladders are for sale.
        beside: modules outside the layers whose ladders are for sale too. All their
            work is in their own price list.
        signals: how many numbers the enclave says of each position.
    """

    def __init__(
        self,
        cache: SupportCache,
        max_loops: int,
        layers: Iterable[nn.Module] = (),
        signals: int = 0,
        beside: Iterable[nn.Module] = (),
    ) -> None:
        super().__init__()
        self._cache = [cache]  # in a list, so it is not registered twice
        self.max_loops = max_loops
        self.points = sale_points(max_loops)
        if not self.points:
            raise ValueError(
                f"effort sells loops after the first {FREE}, so the solve needs more "
                f"than that (got a budget of {max_loops})"
            )
        dim, blocks = cache.dim, len(self.points)
        ends = self.points[1:] + [max_loops]
        cost = torch.tensor([float(b - a) for a, b in zip(self.points, ends)])
        self.register_buffer("cost", cost, persistent=False)
        layers = list(layers)
        found = [ladder for layer in layers for ladder in ladders(layer)]
        others = [ladder for module in beside for ladder in ladders(module)]
        self._ladders = by_name([*found, *others])  # the decoder owns them
        # Multiplications one loop takes per position: every matrix it goes through.
        # The unit the ladders' costs are turned into loops with.
        weights = {id(p): p for layer in layers for p in layer.parameters()}.values()
        self.loop_work = float(
            sum(p.numel() for p in weights if not is_lazy(p) and p.dim() > 1)
            + sum(ladder.standing_work for ladder in found)
        )
        width = dim + 1 + signals + len(self._ladders)
        self.signals = signals
        self.depth = Ledger(cache, blocks, blocks, width, tapered=True)
        self.books = nn.ModuleDict(
            {
                name: Ledger(
                    cache, 2 * blocks - 1, group[0].rungs, width, tapered=False
                )
                for name, group in self._ladders
            }
        )
        self.register_buffer("price", torch.zeros(len(PRICED)))
        self.register_buffer("sales", torch.zeros(1))
        self.think = nn.Linear(3 * dim + 1 + len(self._ladders), dim)
        self.step = nn.Parameter(torch.randn(blocks, dim))
        self.question = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.output.weight)
        # What every solve outside training is run at.
        self.level = DEFAULT
        # Probes: ``blind`` hands each position another's bids; ``silent`` drops the
        # chain of thought.
        self.blind = False
        self.silent = False
        self._forwards = 0
        self._turn = 0
        # Sales the last full solve got to before it settled; trials take turns there.
        self._reached = len(self.points)
        self._running: Dict[str, float] = {}
        self._asked: Optional[Tensor] = None
        self._due: Optional[Dict[str, object]] = None
        self._clear()

    def extra_repr(self) -> str:
        names = [name for name, _ in self._ladders]
        return (
            f"points={self.points}, max_loops={self.max_loops}, ladders={names}, "
            f"level={self.level}"
        )

    @property
    def cache(self) -> SupportCache:
        return self._cache[0]

    def _clear(self) -> None:
        self._running_at = "max"
        self._valid: Optional[Tensor] = None
        self._docs: Optional[Tensor] = None
        self._thinking: Optional[Tensor] = None
        self._stopped_at: Optional[Tensor] = None
        self._held: Optional[Tensor] = None
        self._previous: Optional[Tensor] = None
        self._word: Optional[Tensor] = None
        self._closing = False
        self._loops = 0
        self._chain: List[Tuple[int, Tensor, Tensor]] = []
        self._asker: Optional[Tensor] = None
        self._marks: List[Tensor] = []
        self._states: List[Tensor] = []
        # Per sale: ``(bids, cost)`` of every purchase, loops first, then rungs.
        self._offers: List[Tuple[Tensor, Tensor]] = []
        # For the ladder on trial: the sale it was tried at, whether something was held,
        # the mark there, and the states each number of rungs led to.
        self._tried: Dict[str, Tuple[int, bool, Tensor, List[Tensor]]] = {}
        self._costs: Dict[str, Tensor] = {}
        self._climbed: Dict[str, List[Tensor]] = {}
        # Share of each ladder every position has on its shelf, ``[B, T, ladders]``.
        self._holds: Optional[Tensor] = None
        self._read: Optional[Tensor] = None

    # --- one solve ---------------------------------------------------------------

    def ask(self, ends: Tensor, real: Optional[Tensor]) -> None:
        """Generation: only the tip has to answer. ``ends`` [B, T] is the last token
        each position has read and ``real`` [B] the length of each row's text. The
        tip is the last two positions, since a new byte is written from the one
        before the patch it opens."""
        ends = ends.clamp_min(0)
        if real is None:
            real = ends.amax(1) + 1
        has_text = ends < real.view(-1, 1)
        opened = F.pad(ends[:, 1:] > ends[:, :-1], (1, 0), value=True) & has_text
        rank = opened.flip(1).cumsum(1).flip(1)
        self._asked = opened & (rank <= 2)

    def begin(
        self, inputs: Tensor, valid: Optional[Tensor], docs: Optional[Tensor]
    ) -> None:
        asked, self._asked = self._asked, None
        self._clear()
        self._due = None
        shape = inputs.shape[:2]
        if valid is None:
            valid = torch.ones(shape, dtype=torch.bool, device=inputs.device)
        self._valid = valid.to(device=inputs.device, dtype=torch.bool)
        self._docs = docs
        self._thinking = self._valid.clone()
        self._stopped_at = torch.zeros(shape, dtype=torch.long, device=inputs.device)
        self._asked_now = self._valid if asked is None else asked & self._valid
        trained = self.training and torch.is_grad_enabled()
        if trained:
            level = CYCLE[self._forwards % len(CYCLE)]
            self._forwards += 1
        else:
            level = self.level
        # Nothing can be priced before there are receipts.
        ready = bool(self.depth.known.any()) and bool(self.sales > 0)
        self._running_at = level if ready else "max"
        self._trained = trained
        # A set enters the cache with its receipts or not at all.
        self.cache.admits = self.full
        self._measure = None
        if self.full and trained and self._ladders:
            # One ladder at one sale per solve, so the cost of trying does not grow with
            # the number of things for sale. Tried on empty shelves and on full ones:
            # what a purchase is worth depends on what is held already.
            turn, self._on_trial = divmod(self._turn, len(self._ladders))
            turn, self._measure = divmod(turn, self._reached)
            self._bare = turn % 2 == 0
            self._turn += 1
        self._holds = torch.zeros(*shape, len(self._ladders), device=inputs.device)
        with torch.no_grad():
            for name, group in self._ladders:
                work = sum(m.price_list(self._valid, docs) for m in group)
                self._costs[name] = work.float() / self.loop_work
                for module in group:
                    module.open_sale()

    def hear(self, signals: Tensor) -> None:
        """What the enclave said of each position in this loop, ``[B, T, signals]``."""
        self._word = signals.detach().float()

    @property
    def full(self) -> bool:
        """Whether this solve sells nothing: every position runs every loop."""
        return self._running_at == "max"

    def hold(self, hidden_states: Tensor, loop: int) -> Tensor:
        """Positions that stopped keep their state, until the last loop."""
        if self._held is None or self._closing or loop >= self.max_loops:
            return hidden_states
        held = self._held.to(hidden_states.dtype)
        return torch.where(self._thinking.unsqueeze(-1), hidden_states, held)

    @torch.no_grad()
    def sell(
        self,
        hidden_states: Tensor,
        loop: int,
        stop: bool,
        ahead: Optional[Callable[[Tensor], Tensor]] = None,
    ) -> bool:
        """After each loop: take bids if a block is for sale. Returns whether the solve
        is over; ``stop`` is what the solve itself says. ``ahead`` runs one more loop
        from a state and leaves no trace."""
        self._loops = loop
        if self._closing or loop >= self.max_loops:
            return True
        if self._ladders and loop <= self.points[0]:
            stop = False  # nothing has been bought yet, so nothing has settled
        current = hidden_states.detach().float()
        previous, self._previous = self._previous, current
        if loop in self.points and previous is not None and not stop:
            point = self.points.index(loop)
            # What a stored vector would hold if this position were one.
            dtype = self.think.weight.dtype
            _, correction, _, _ = self.cache.converse(current.to(dtype))
            for _, group in self._ladders:
                for module in group:
                    module.advice = correction
            if point == self._measure and ahead is not None:
                mark = self._mark(current, current - previous)
                self._try_rungs(hidden_states.detach(), mark, point, ahead)
            self._take_bids(current, previous, correction, point)
        if self.full:
            return stop
        stopped = self._valid & ~self._thinking
        if not (stop or not bool((self._thinking & self._asked_now).any())):
            return False
        if not bool(stopped.any()):
            return True
        self._closing = True
        return False

    def _try_rungs(
        self,
        state: Tensor,
        mark: Tensor,
        point: int,
        ahead: Callable[[Tensor], Tensor],
    ) -> None:
        """Run the next loop once with every number of rungs of the ladder on trial, all
        else equal."""
        word = self._word
        name, group = self._ladders[self._on_trial]
        if self._bare:
            mark = mark.clone()
            mark[..., self._on_trial - len(self._ladders)] = 0.0
        kept = [module.set_aside() for module in group]
        states = []
        for rungs in range(group[0].rungs + 1):
            for module, before in zip(group, kept):
                module.put_back((None, None) if self._bare else before)
                module.order(torch.full_like(self._stopped_at, rungs))
            states.append(ahead(state).detach().float())
        for module, before in zip(group, kept):
            module.put_back(before)
        held = not self._bare and group[0].shelf is not None
        self._tried[name] = (point, held, mark, states)
        self._word = word

    def _mark(self, current: Tensor, move: Tensor) -> Tensor:
        size = move.norm(dim=-1, keepdim=True) / current.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-12)
        parts = [_unit_rms(current), size.clamp_min(1e-4).log10()]
        if self.signals:
            word = self._word
            if word is None:
                word = current.new_zeros(*current.shape[:2], self.signals)
            parts.append(word)
        return torch.cat([*parts, CLIP * self._holds], -1)

    def _page(self, point: int, held: bool) -> int:
        """Where a ladder's ledger keeps a sale. A first purchase and one that replaces
        what is held are worth different things. Nothing is held at the first sale."""
        return len(self.points) + point - 1 if held else point

    def _take_bids(
        self, current: Tensor, previous: Tensor, correction: Tensor, point: int
    ) -> None:
        move = current - previous
        mark = self._mark(current, move)
        gains, _ = self.depth.forecast(mark, point)
        bid = best_rate(gains, self.cost, point)
        climbs = {}
        for i, (name, _) in enumerate(self._ladders):
            gains, _ = self.books[name].forecast(mark, self._page(point, False))
            held = self._holds[..., i : i + 1] > 0
            if bool(held.any()):
                again, _ = self.books[name].forecast(mark, self._page(point, True))
                gains = torch.where(held, again, gains)
            climbs[name] = rung_bids(gains, self._costs[name]).cummin(-1).values
        if self._trained and self.full:
            self._marks.append(mark)
            self._states.append(current)
            self._offer(bid, climbs, point)
        if self.blind:
            by = max(bid.shape[1] // 2, 1)
            bid = bid.roll(by, dims=1)
            climbs = {name: bids.roll(by, dims=1) for name, bids in climbs.items()}
        price = None
        if not self.full:
            price = self.price[PRICED.index(self._running_at)]
        # Whoever is still here may read further, also before the closing loop.
        for i, (name, group) in enumerate(self._ladders):
            there = self._costs[name] > 0
            wants = there if price is None else there & (climbs[name] > price)
            climbed = wants.cumprod(-1).sum(-1) * self._thinking
            self._climbed.setdefault(name, []).append(climbed)
            share = climbed.float() / group[0].rungs
            self._holds[..., i] = torch.where(climbed > 0, share, self._holds[..., i])
            for module in group:
                module.order(climbed)
        buys = self._thinking
        if price is not None:
            buys = buys & (bid > price)
            leaves = self._thinking & ~buys
            held = current if self._held is None else self._held
            self._held = torch.where(leaves.unsqueeze(-1), current, held)
            self._stopped_at = self._stopped_at.masked_fill(leaves, self._loops)
            self._thinking = buys
        unit = self.depth.spread(point).mean().clamp_min(1e-6) / self.cost.mean()
        bids = torch.stack([bid, *(bids[..., 0] for bids in climbs.values())], -1)
        vector = torch.cat(
            [
                _unit_rms(current),
                correction.float(),
                _unit_rms(move),
                (bids / unit).clamp(-CLIP, CLIP),
            ],
            dim=-1,
        )
        self._chain.append((point, vector, buys))
        asker = _unit_rms(current)
        if self._asker is not None:
            asker = torch.where(buys.unsqueeze(-1), asker, self._asker)
        self._asker = asker

    def _offer(self, bid: Tensor, climbs: Dict[str, Tensor], point: int) -> None:
        """Put this sale's bids on record, each no higher than the one it needs: the
        loops that lead here, and the rungs below."""
        needs = self._offers[-1][0][..., 0] if self._offers else None
        bids = [bid.unsqueeze(-1), *climbs.values()]
        if needs is not None:
            bids = [torch.minimum(b, needs.unsqueeze(-1)) for b in bids]
        costs = [self.cost[point].expand_as(bid).unsqueeze(-1)]
        costs += [self._costs[name] for name in climbs]
        self._offers.append((torch.cat(bids, -1), torch.cat(costs, -1)))

    def forward(self, hidden_states: Tensor, record: bool) -> Tensor:
        """What each position's chain of thought adds to its input, ``[B, T, D]``."""
        if self.silent or not self._chain:
            return torch.zeros_like(hidden_states)
        dtype = self.output.weight.dtype
        steps = [point for point, _, _ in self._chain]
        vectors = torch.stack([v for _, v, _ in self._chain], 2).to(dtype)  # [B,T,S,-1]
        bought = torch.stack([b for _, _, b in self._chain], 2)  # [B, T, S]
        thoughts = _unit_rms(F.gelu(self.think(vectors) + self.step[steps]))
        asks = F.normalize(self.question(self._asker.to(dtype)), dim=-1)
        scores = math.sqrt(self.cache.dim) * torch.einsum(
            "btd,btsd->bts", asks, F.normalize(thoughts, dim=-1)
        )
        # A position that bought nothing has nothing to read.
        scores = scores.float().masked_fill(~bought, -1e4)
        share = scores.softmax(-1) * bought
        read = torch.einsum("bts,btsd->btd", share.to(dtype), thoughts)
        out = self.output(read)
        if record:
            with torch.no_grad():
                size = hidden_states.detach().float().norm().clamp_min(1e-12)
                self._read = out.detach().float().norm() / size
        return out.to(hidden_states.dtype)

    # --- after the solve ---------------------------------------------------------

    @torch.no_grad()
    def release(self, hidden_states: Tensor) -> None:
        """Read the solve out; keep what the receipts need until the loss is known."""
        if self._valid is None:
            return
        if self._trained:
            count = self._valid.sum().clamp_min(1)
            if self.full:
                self._reached = max(len(self._states), 1)
            if not self.full:
                used = torch.where(
                    self._stopped_at > 0, self._stopped_at + 1, self._loops
                )
                mean = float((used * self._valid).sum() / count)
                self._track({f"effort_spent_{self._running_at}": mean})
                for name, climbed in self._climbed.items():
                    rungs = torch.stack(climbed, -1)  # [B, T, sales]
                    steps = torch.arange(
                        self._costs[name].shape[-1], device=rungs.device
                    )
                    taken = (steps.view(-1, 1) < rungs.unsqueeze(-2)).sum(-1)
                    paid = (self._costs[name] * taken).sum(-1)
                    most = (rungs.amax(-1) * self._valid).sum() / count
                    self._track(
                        {
                            f"effort_{name}_paid_{self._running_at}": float(
                                (paid * self._valid).sum() / count
                            ),
                            f"effort_{name}_rungs_{self._running_at}": float(most),
                        }
                    )
            elif self._states and self.cache.newcomer is not None:
                self._due = {
                    "marks": self._marks,
                    "offers": self._offers,
                    "states": self._states + [hidden_states.detach().float()],
                    "tried": self._tried,
                    "valid": self._valid,
                    "docs": self._docs,
                    "newcomer": self.cache.newcomer,
                }
            if self._read is not None:
                self._track({"effort_thought_size": float(self._read)})
        for _, group in self._ladders:
            for module in group:
                module.close_sale()
        self._clear()

    def settle(
        self, grade: Callable[[Tensor, int], Tuple[Tensor, Tensor]]
    ) -> Optional[Tensor]:
        """Pay out one full solve. ``grade(states [P, T, D], row)`` gives the bits each
        position's prediction cost in each of ``P`` states, and which positions have
        one. Returns the forecast's loss as a gradient only: the value is zero."""
        due, self._due = self._due, None
        if due is None:
            return None
        slot, row, places = due["newcomer"]
        valid, docs, tried = due["valid"], due["docs"], due["tried"]
        marks = {point: mark[row] for point, mark in enumerate(due["marks"])}
        with torch.no_grad():
            runs = [due["states"], *(states for *_, states in tried.values())]
            states = torch.stack([state[row] for run in runs for state in run])
            bits, paid = grade(states, row)
            runs = list(bits.float().split([len(run) for run in runs]))
            # Blocks the solve settled before: they would have changed nothing.
            missing = len(self.points) + 1 - len(runs[0])
            runs[0] = torch.cat([runs[0], runs[0][-1:].expand(missing, -1)])
            gains = [(run[:-1] - run[1:]).t() for run in runs]  # [T, goods] each
            paid = paid & valid[row]
            if docs is not None:
                same = docs[row, 1:] == docs[row, :-1]
                paid = paid & F.pad(same, (0, 1), value=False)
            for gain in gains:
                paid = paid & gain.isfinite().all(-1)
        if not bool(paid.any()):
            for book in (self.depth, *self.books.values()):
                book.forget(slot)
            return None
        losses = []
        self._simulate(
            [bids[row][paid, 0] for bids, _ in due["offers"]], gains[0][paid]
        )
        kinds = [("", self.depth, marks, gains[0], paid)]
        for (name, (point, held, mark, _)), gain in zip(tried.items(), gains[1:]):
            mark, page = mark[row], self._page(point, held)
            cost = self._due_cost(due, name, point)[row]
            self._simulate_rungs(name, mark[paid], cost[paid], gain[paid], page)
            # A position with nothing behind its window says nothing of reading.
            able = paid & (cost[..., 0] > 0)
            kinds.append((f"{name}_", self.books[name], {page: mark}, gain, able))
        told = set()
        for name, book, known, gain, able in kinds:
            if not bool(able.any()):
                continue
            loss, readings = book.learn(
                {p: m[able] for p, m in known.items()}, gain[able]
            )
            if loss is not None:
                losses.append(loss)
            self._track({f"effort_{name}{key}": v for key, v in readings.items()})
            book.remember(slot, places, known, gain, able)
            told.add(id(book))
        for book in self.books.values():
            if id(book) not in told:
                book.forget(slot)
        self._reprice(due["offers"], valid)
        return torch.stack(losses).sum() if losses else None

    def _due_cost(self, due: Dict[str, object], name: str, point: int) -> Tensor:
        """What each rung of ``name`` cost everyone at a sale, ``[B, T, rungs]``."""
        at = 1
        for other, group in self._ladders:
            rungs = group[0].rungs
            if other == name:
                return due["offers"][point][1][..., at : at + rungs]
            at += rungs
        raise KeyError(name)

    @torch.no_grad()
    def _simulate(self, bids: List[Tensor], gains: Tensor) -> None:
        """Bits per position that a medium budget for loops alone would have bought on
        this document: spent by these bids, blindly, and with the answers in hand."""
        if not self.depth.updates[0] > 0:
            return
        bids = torch.stack(bids, -1)
        reached = bids.shape[-1]
        cost = self.cost[:reached]
        loops = self._for_sale("medium")
        real = gains[:, :reached]
        best = torch.stack([best_rate(gains, self.cost, j) for j in range(reached)], -1)
        out = {}
        for name, offers in (("bids", bids), ("hindsight", best)):
            offers = offers.cummin(-1).values
            bought = (offers > clearing_price(offers, cost, loops)).float()
            out[f"effort_bought_{name}"] = float((bought * real).sum(-1).mean())
            if name == "bids":
                blindly = (bought.mean(0) * real.mean(0)).sum()
                out["effort_bought_blindly"] = float(blindly)
        self._track(out)

    @torch.no_grad()
    def _simulate_rungs(
        self, name: str, mark: Tensor, cost: Tensor, gains: Tensor, page: int
    ) -> None:
        """The same for one ladder, at what medium effort charges now."""
        if not (self.sales > 0 and self.books[name].updates[page] > 0):
            return
        price = self.price[PRICED.index("medium")]
        out = {}
        forecast, _ = self.books[name].forecast(mark, page)
        for kind, expected in (("bids", forecast), ("hindsight", gains)):
            bids = rung_bids(expected, cost)
            bought = ((bids > price) & (cost > 0)).cumprod(-1).float()
            out[f"effort_{name}_bought_{kind}"] = float((bought * gains).sum(-1).mean())
            if kind == "bids":
                # The same rungs, handed out without looking, where there are any.
                able = (cost > 0).float()
                share = bought.sum(0) / able.sum(0).clamp_min(1)
                blindly = (share * able * gains).sum(-1).mean()
                out[f"effort_{name}_bought_blindly"] = float(blindly)
        self._track(out)

    def _for_sale(self, level: str) -> float:
        """Mean loops a position may buy at a level, past the free ones and the last."""
        return max(EFFORT[level] * self.max_loops - FREE - 1, 0.0)

    @torch.no_grad()
    def _reprice(self, offers: List[Tuple[Tensor, Tensor]], valid: Tensor) -> None:
        """Clear one market for everything: loops and rungs, at every sale."""
        bids = torch.cat([bid[valid] for bid, _ in offers], -1)
        cost = torch.cat([cost[valid] for _, cost in offers], -1)
        prices = [clearing_price(bids, cost, self._for_sale(name)) for name in PRICED]
        rate = max(1 - DECAY, 1.0 / (float(self.sales) + 1.0))
        self.price.lerp_(torch.stack(prices).to(self.price), rate)
        self.sales.add_(1)

    # --- readings ----------------------------------------------------------------

    def _track(self, values: Dict[str, float], decay: float = 0.95) -> None:
        for key, value in values.items():
            old = self._running.get(key)
            self._running[key] = (
                value if old is None else decay * old + (1 - decay) * value
            )

    def get_metrics(self) -> Dict[str, float]:
        out = dict(self._running)
        for kind in ("", *(f"{name}_" for name, _ in self._ladders)):
            flat = out.pop(f"effort_{kind}error_mean", 0.0)
            for name in ("cache", "alone"):
                error = out.pop(f"effort_{kind}error_{name}", None)
                if error is not None and flat > 0:
                    # Share of the variance explained, beyond the running means.
                    out[f"effort_{kind}skill_{name}"] = 1.0 - error / flat
        if self.sales > 0:
            for name, value in zip(PRICED, self.price.tolist()):
                out[f"effort_price_{name}"] = value
        if self.depth.updates[0] > 0:
            for point, value in zip(self.points, self.depth.gain_mean[0].tolist()):
                out[f"effort_gain_after_{point}"] = value
        for name, book in self.books.items():
            # First purchases only: what a rung adds to a position that holds nothing.
            seen = book.updates > 0
            seen[len(self.points) :] = False
            if bool(seen.any()):
                gains = book.gain_mean[seen].mean(0).tolist()
                for rung, value in enumerate(gains, start=1):
                    out[f"effort_{name}_gain_rung_{rung}"] = value
        return out
