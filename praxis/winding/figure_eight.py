"""FigureEight: a route around two loops that share a point and not a plane.

Every patch sets one dial per group, a signed angle. Above zero it goes round the first
loop, a turn about one axis; below zero round the second, a turn about another. The
second loop is folded up out of the first one's plane by ``bend``: 0 is a figure-eight
drawn flat, whose loops turn about one axis in opposite directions, and 90 degrees is a
corner. The route is the running product of the turns, as a unit quaternion.

**Order.** Turns about one axis add up, so a flat eight can only say how far each way
was gone in total. Turns about two axes do not commute: at almost every angle, no two
different lists of trips end in the same place (the two loops generate a free group).
The component along the third axis is there only because of the order.

**Coarse to fine.** The route between two patches is ``P_s^-1 P_t``, so any stretch can
be read from the running products. The looks form a ladder (praxis/ladders.py):

======  ==========================================================================
rung    what the position sees of the route behind it
======  ==========================================================================
1       all of it since its document began, as one turn
2-4     8 points on it, 16, 4 and 1 patches apart
======  ==========================================================================

**Constellations.** A look sums its points through a pattern: 8 signed weights out of a
learned bank that starts as noise. The bank is the same at every coarseness. Patterns
are picked by a hinge: the best match has full say, one that trails it by more than the
margin has none. The question is put by the state, by what the stored support vectors
answered it at the sale (``advice``), and by what the coarser look found, so a coarse
look decides what a finer one looks for.

The dials read the decoder's input, so the route is one fact about the text for the
whole solve. What a look found returns through a map that starts at zero.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.ladders import Ladder

GROUPS = 16
# Widest and narrowest turn a single patch can make, over the groups. A wide group
# forgets within a few patches, a narrow one carries over hundreds.
WIDEST, NARROWEST = math.pi / 2, math.pi / 32
# Patches between the points of each finer look, and how many points it has.
SPACING = (16, 4, 1)
POINTS = 8
PATTERNS = 8
# Width patterns are matched in, and the scale of the match in margins.
WIDTH = 64
SHARPNESS = 4.0


def _unit_rms(x: Tensor) -> Tensor:
    return x / x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


def turn_after(a: Tensor, b: Tensor) -> Tensor:
    """The quaternion product ``a b``, ``[..., 4]``: the route ``a``, then ``b``."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def back(a: Tensor) -> Tensor:
    """The route walked backward: the inverse of a unit quaternion."""
    return a * a.new_tensor([1.0, -1.0, -1.0, -1.0])


def running_product(turns: Tensor) -> Tensor:
    """``turns`` ``[B, T, G, 4]`` to ``[B, T + 1, G, 4]``: the route before each patch,
    and after the last, in ``log2 T`` steps."""
    step, length = 1, turns.shape[1]
    while step < length:
        joined = turn_after(turns[:, :-step], turns[:, step:])
        turns = torch.cat([turns[:, :step], F.normalize(joined, dim=-1)], 1)
        step *= 2
    start = torch.zeros_like(turns[:, :1])
    start[..., 0] = 1.0
    return torch.cat([start, turns], 1)


def hinge_share(scores: Tensor) -> Tensor:
    """Each pattern's say: 1 for the best, less by what it trails, 0 past the margin."""
    return (1.0 - (scores.amax(-1, keepdim=True) - scores)).clamp_min(0.0)


class FigureEight(Ladder, nn.Module):
    """A route of turns about two axes, read coarse to fine.

    Args:
        config: model config; reads ``hidden_size``.
        groups: routes walked side by side, each with its own dial and bend.
    """

    ladder = "winding"
    rungs = 1 + len(SPACING)

    def __init__(self, config: Any, groups: int = GROUPS) -> None:
        super().__init__()
        dim = config.hidden_size
        self.dim, self.groups = dim, groups
        narrowing = torch.linspace(0.0, 1.0, groups)
        reach = WIDEST * (NARROWEST / WIDEST) ** narrowing
        self.register_buffer("widest", reach, persistent=False)
        self.dial = nn.Linear(dim, groups, bias=False)
        nn.init.normal_(self.dial.weight, std=dim**-0.5)
        # How far each group's fold has moved from a right angle, in radians. Weight
        # decay pulls it back to the corner.
        self.fold = nn.Parameter(torch.zeros(groups))
        self.patterns = nn.Parameter(torch.randn(PATTERNS, POINTS))
        self.names = nn.Parameter(torch.randn(PATTERNS, WIDTH))
        self.zoom = nn.Parameter(torch.zeros(len(SPACING), WIDTH))
        self.ask = nn.Linear(dim, WIDTH, bias=False)
        self.advise = nn.Linear(dim, WIDTH, bias=False)
        self.refine = nn.Linear(4 * groups, WIDTH, bias=False)
        nn.init.zeros_(self.refine.weight)
        self.tell = nn.ModuleList(
            [nn.Linear(4 * groups, dim, bias=False) for _ in range(self.rungs)]
        )
        for line in self.tell:
            nn.init.zeros_(line.weight)
        # Probes: ``flat`` takes the fold out; ``unadvised`` picks patterns without
        # the stored vectors.
        self.flat = False
        self.unadvised = False
        self._route: Optional[Tuple[Tensor, Tensor]] = None
        self._seen: Dict[str, Tensor] = {}
        self._readings: Dict[str, float] = {}

    def extra_repr(self) -> str:
        return (
            f"groups={self.groups}, spacing={SPACING}, points={POINTS}, "
            f"patterns={PATTERNS}"
        )

    # --- the route ---------------------------------------------------------------

    def _turns(self, dials: Tensor) -> Tensor:
        """Each dial's trip as a quaternion, ``[..., G, 4]``."""
        bend = math.pi / 2 + self.fold.float()
        if self.flat:
            bend = torch.zeros_like(bend)
        far, size = torch.cos(dials.abs() / 2), torch.sin(dials.abs() / 2)
        first = dials >= 0
        none = torch.zeros_like(size)
        side = torch.where(first, none, bend.sin() * size)
        up = torch.where(first, size, -bend.cos() * size)
        return torch.stack([far, side, none, up], -1)

    @torch.compiler.disable
    def begin(
        self,
        inputs: Tensor,
        valid: Optional[Tensor] = None,
        docs: Optional[Tensor] = None,
    ) -> None:
        """Walk this forward's route; ``docs`` [B, T] says where documents change."""
        batch, length = inputs.shape[:2]
        self._seen = {}
        with torch.autocast(inputs.device.type, enabled=False):
            dials = self.dial(_unit_rms(inputs.float()).to(self.dial.weight.dtype))
            dials = self.widest.float() * dials.float().tanh()
            if valid is not None:
                dials = dials * valid.to(dials).unsqueeze(-1)
            route = running_product(self._turns(dials))
        at = torch.arange(length, device=inputs.device).expand(batch, length)
        start = torch.zeros_like(at)
        if docs is not None:
            new = F.pad(docs[:, 1:length] != docs[:, : length - 1], (1, 0))
            start = (at * new).cummax(1).values
        self._route = (route, start)
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                real = torch.ones_like(dials) if valid is None else dials != 0
                count = real.sum().clamp_min(1)
                self._seen["dial"] = dials.abs().sum() / count * (180 / math.pi)
                self._seen["second_loop"] = (dials < 0).sum() / count
                bend = 90.0 + self.fold.float() * (180 / math.pi)
                self._seen["bend_mean"] = bend.mean()
                self._seen["bend_least"] = bend.min()
                self._seen["bend_most"] = bend.max()

    def release(self) -> None:
        """Drop the forward's route; keep the trained solve's readings."""
        if self._seen:
            values = torch.stack([v.float() for v in self._seen.values()]).tolist()
            self._readings = dict(zip(self._seen, values))
        self._route, self._seen = None, {}

    def price_list(self, valid: Tensor, docs: Optional[Tensor]) -> Tensor:
        tell = 4 * self.groups * self.dim
        whole = 16 * self.groups + tell
        matched = (2 * self.dim + 4 * self.groups + PATTERNS) * WIDTH
        fine = whole + matched + PATTERNS * POINTS + 4 * POINTS * self.groups
        costs = valid.new_tensor([whole] + [fine] * len(SPACING), dtype=torch.float32)
        return costs * valid.unsqueeze(-1)

    # --- looking back ------------------------------------------------------------

    @torch.compiler.disable
    def forward(self, hidden_states: Tensor) -> Tensor:
        if self._route is None:
            return hidden_states
        found = self._look_back(hidden_states)
        if found is None:
            return hidden_states
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                norm = hidden_states.detach().float().norm().clamp_min(1e-12)
                self._seen["read_size"] = found.detach().float().norm() / norm
        return hidden_states + found.to(hidden_states.dtype)

    def _look_back(self, state: Tensor) -> Optional[Tensor]:
        """What the looks tell the state, ``[B, T, D]``; held until the next purchase."""
        if self.on_sale:
            bought, self.pending = self.pending, None
            if bought is None:
                return self.shelf
        else:
            bought = torch.full(state.shape[:2], self.rungs, device=state.device)
        if self.limit is not None:
            bought = bought.clamp(max=self.limit)
        if not bool((bought > 0).any()):
            return self.shelf
        with torch.autocast(state.device.type, enabled=False):
            told = self._read(state, bought)
        if not self.on_sale:
            return told
        if self.shelf is not None:
            told = torch.where((bought > 0).unsqueeze(-1), told, self.shelf.detach())
        self.shelf = told
        return told

    def _read(self, state: Tensor, bought: Tensor) -> Tensor:
        route, start = self._route
        dtype = self.ask.weight.dtype
        here = route[:, 1:]
        whole = turn_after(back(self._at(route, start.unsqueeze(-1)))[:, :, 0], here)
        found = whole.flatten(-2)
        told = self.tell[0](found.to(dtype)) * (bought >= 1).unsqueeze(-1)
        question = self.ask(_unit_rms(state.float()).to(dtype))
        own = question
        if self.advice is not None and not self.unadvised:
            question = question + self.advise(_unit_rms(self.advice.float()).to(dtype))
        advised = question
        names = F.normalize(self.names.float(), dim=-1)
        patterns = F.normalize(self.patterns.float(), dim=-1)
        ends = torch.arange(1, route.shape[1], device=state.device).view(1, -1, 1)
        steps = torch.arange(1, POINTS + 1, device=state.device)
        shares: List[Tensor] = []
        for rung, apart in enumerate(SPACING, start=2):
            has = bought >= rung
            if not bool(has.any()):
                break
            # A coarse look decides what the next one looks for.
            question = question + self.refine(found.to(dtype))
            asked = (question + self.zoom[rung - 2]).float()
            share = hinge_share(SHARPNESS * F.normalize(asked, dim=-1) @ names.t())
            weights = F.normalize(share @ patterns, dim=-1)  # [B, T, POINTS]
            # Points before the document stop at its start.
            places = torch.maximum(ends - apart * steps, start.unsqueeze(-1))
            behind = self._at(route, places)  # [B, T, POINTS, G, 4]
            behind = torch.einsum("btp,btpgq->btgq", weights, back(behind))
            found = turn_after(behind, here).flatten(-2)
            told = told + self.tell[rung - 1](found.to(dtype)) * has.unsqueeze(-1)
            shares.append(share.detach())
        if shares and self.training and torch.is_grad_enabled():
            self._record(torch.stack(shares, 2), own, advised, names, patterns, bought)
        return told

    @staticmethod
    def _at(route: Tensor, places: Tensor) -> Tensor:
        """The route at ``places`` ``[B, T, P]``, as ``[B, T, P, G, 4]``."""
        rows = torch.arange(route.shape[0], device=route.device).view(-1, 1, 1)
        return route[rows, places]

    # --- readings ----------------------------------------------------------------

    @torch.no_grad()
    def _record(
        self,
        share: Tensor,
        own: Tensor,
        advised: Tensor,
        names: Tensor,
        patterns: Tensor,
        bought: Tensor,
    ) -> None:
        said = share / share.sum(-1, keepdim=True)
        said = said[bought >= 2]
        each = torch.special.entr(said).sum(-1).exp().mean()
        together = torch.special.entr(said.flatten(0, -2).mean(0)).sum().exp()
        self._seen["patterns_each"] = each
        self._seen["patterns_together"] = together
        weight = patterns.square()
        self._seen["pattern_points"] = torch.special.entr(weight).sum(-1).exp().mean()
        if self.advice is not None:
            alone = F.normalize(own.float(), dim=-1) @ names.t()
            asked = F.normalize(advised.float(), dim=-1) @ names.t()
            moved = (alone.argmax(-1) != asked.argmax(-1))[bought >= 2]
            self._seen["pattern_moved"] = moved.float().mean()

    def get_metrics(self) -> Dict[str, float]:
        return {f"winding/{key}": value for key, value in self._readings.items()}
