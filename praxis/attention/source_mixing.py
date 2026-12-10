"""K/V source mixing: keys and values built from a learned mix of several states.

WhiteMatter (Zhang and Ren, arXiv:2608.18486) builds each layer's keys and values
from a mix of the inputs to every layer of the token's stack, so a shallow layer
can read deep state and a deep layer shallow state. This module keeps the
mechanism and leaves the choice of states, the *sources*, to a profile:

* **Router.** Per position, a linear map from the concatenated sources to one
  weight per source for the keys and another for the values. The weights are
  signed and not normalized, as in WhiteMatter: weights that must add to 1 can
  only average their sources, while free weights can also take the difference
  between two of them, at any gain. The router starts as the identity on the
  layer's own input, so an untrained model is exactly the unmixed one.
* **Scale.** The mix is rescaled to the RMS of the layer's own input at each
  position, which is the job of WhiteMatter's RMSNorm after the mix: the scale
  stays fixed, so a difference between near-equal sources reads as a direction.
  At the identity the rescale is exactly 1.
* **Bank.** Every source a mixing layer has produced in the current solve, in
  call order. The decoder clears it at the start of every forward and of every
  probe solve, so a solve never reads another solve's states.

Profiles choose which bank entries a layer reads (``kv_mixing`` registry):
``loop_history`` reads the layer's own input from the previous loops of a
recurrent solve. A WhiteMatter-style depth mix would read the other layers'
entries from the same pass; it needs a profile, not new plumbing.

Only keys and values are mixed. Queries come from the layer's own input.
"""

from contextlib import contextmanager
from functools import partial
from typing import Iterable, Iterator, List, Optional, Tuple

import torch
from torch import Tensor, nn

from praxis import registry
from praxis.registry import Entry

_GROUP = {"group": "source_mixing", "group_order": 46}


def _rms(x: Tensor) -> Tensor:
    return x.float().pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt().to(x.dtype)


class SourceBank:
    """The sources mixing layers produced in one solve, in call order."""

    def __init__(self) -> None:
        self.entries: List[Tuple[nn.Module, Tensor]] = []

    def clear(self) -> None:
        self.entries.clear()

    def add(self, owner: nn.Module, source: Tensor, keep: Optional[int] = None) -> None:
        """Record ``owner``'s source, keeping only its latest ``keep`` entries."""
        self.entries.append((owner, source))
        if keep is not None:
            mine = [i for i, (o, _) in enumerate(self.entries) if o is owner]
            for i in reversed(mine[: max(0, len(mine) - keep)]):
                del self.entries[i]

    def of(self, owner: nn.Module) -> List[Tensor]:
        """``owner``'s entries, oldest first."""
        return [s for o, s in self.entries if o is owner]


class KVSourceMixing(nn.Module):
    """Mix ``sources`` states (the layer's own input first) into keys and values.

    Subclasses choose the other sources (``select``) and how many of their own
    entries the bank keeps (``keep``)."""

    # The per-source weight cards depend on the source count, so each
    # instance adds them (see ``__init__``); these are the same for every mix.
    metric_descriptions = {
        "source_mixing_other_k": {
            "description": (
                "Share of absolute router weight on the other sources, at the loop "
                "with gradient. 0 = the layer reads only its own input."
            ),
            "chart": {
                "title": "Source Mixing: Other Sources' Share",
                "y_label": "share of |weight|",
                "order": 20,
                "series_group": "source_mixing_other",
                "series_label": "keys",
                **_GROUP,
            },
        },
        "source_mixing_other_v": {
            "description": (
                "Share of absolute router weight on the other sources, at the loop "
                "with gradient. 0 = the layer reads only its own input."
            ),
            "chart": {
                "title": "Source Mixing: Other Sources' Share",
                "y_label": "share of |weight|",
                "order": 21,
                "series_group": "source_mixing_other",
                "series_label": "values",
                **_GROUP,
            },
        },
        "source_mixing_opposed_k": {
            "description": (
                "Share of positions weighting the nearest other source (the previous "
                "loop, for loop_history) against the own input: a difference, not an "
                "average."
            ),
            "chart": {
                "title": "Source Mixing: Differences Taken",
                "y_label": "share of positions",
                "order": 30,
                "series_group": "source_mixing_opposed",
                "series_label": "keys",
                **_GROUP,
            },
        },
        "source_mixing_opposed_v": {
            "description": (
                "Share of positions weighting the nearest other source (the previous "
                "loop, for loop_history) against the own input: a difference, not an "
                "average."
            ),
            "chart": {
                "title": "Source Mixing: Differences Taken",
                "y_label": "share of positions",
                "order": 31,
                "series_group": "source_mixing_opposed",
                "series_label": "values",
                **_GROUP,
            },
        },
        "source_mixing_shift_k": {
            "description": (
                "How far the mix moves each position's source from the own input, at "
                "the loop with gradient. Small despite large weights = the sources "
                "nearly agree."
            ),
            "chart": {
                "title": "Source Mixing: Shift from Own Input",
                "y_label": "||mix - own|| / ||own||",
                "order": 40,
                "series_group": "source_mixing_shift",
                "series_label": "keys",
                **_GROUP,
            },
        },
        "source_mixing_shift_v": {
            "description": (
                "How far the mix moves each position's source from the own input, at "
                "the loop with gradient. Small despite large weights = the sources "
                "nearly agree."
            ),
            "chart": {
                "title": "Source Mixing: Shift from Own Input",
                "y_label": "||mix - own|| / ||own||",
                "order": 41,
                "series_group": "source_mixing_shift",
                "series_label": "values",
                **_GROUP,
            },
        },
    }
    READINGS = ("other", "opposed", "shift")

    def __init__(self, config, sources: int, detach: bool = True) -> None:
        super().__init__()
        if sources < 2:
            raise ValueError("source mixing needs at least one source besides the layer's own input")
        self.sources = sources
        self.detach = detach
        hidden = config.hidden_size
        self.router = nn.Linear(sources * hidden, 2 * sources)
        nn.init.zeros_(self.router.weight)
        identity = torch.zeros(2, sources)
        identity[:, 0] = 1.0
        with torch.no_grad():
            self.router.bias.copy_(identity.flatten())
        self.bank: Optional[SourceBank] = None
        # The swap probe: every other source replaced by the own input.
        self.swapped = False
        self._readings: Optional[Tensor] = None
        self._weights: Optional[Tensor] = None
        self.metric_descriptions = {
            **self._weight_cards(),
            **type(self).metric_descriptions,
        }

    def source_labels(self) -> List[str]:
        """Legend labels for the sources, the layer's own input first."""
        return ["own input"] + [f"source {i}" for i in range(1, self.sources)]

    def _weight_cards(self) -> dict:
        cards = {}
        for j, (kind, label) in enumerate((("k", "keys"), ("v", "values"))):
            for i, source in enumerate(self.source_labels()):
                cards[f"source_mixing_weight{i}_{kind}"] = {
                    "description": (
                        f"Mean signed router weight on each source, for {label}, at "
                        "the loop with gradient. 1 on the own input at init; opposite "
                        "signs = a difference."
                    ),
                    "chart": {
                        "title": f"Source Mixing: Router Weights ({label})",
                        "y_label": "weight",
                        "order": j,
                        "series_group": f"source_mixing_weight_{kind}",
                        "series_label": source,
                        **_GROUP,
                    },
                    # Pinned: the caller walk reads class attributes only.
                    "caller": type(self).__name__,
                }
        return cards

    def extra_repr(self) -> str:
        return f"sources={self.sources}, detach={self.detach}"

    def select(self, current: Tensor) -> List[Optional[Tensor]]:
        """The ``sources - 1`` other sources for ``current``; None where missing."""
        raise NotImplementedError

    def keep(self) -> Optional[int]:
        """How many of this layer's own entries the bank must hold."""
        return None

    def forward(self, current: Tensor) -> Tuple[Tensor, Tensor]:
        """Key and value sources for ``current`` [B, T, D], each [B, T, D]."""
        if self.swapped:
            others = [current] * (self.sources - 1)
        else:
            others = [
                s if s is not None and s.shape == current.shape else torch.zeros_like(current)
                for s in self.select(current)
            ]
        if self.bank is not None:
            self.bank.add(self, current.detach() if self.detach else current, self.keep())
        stack = torch.stack([current] + others, dim=2)  # [B, T, n, D]
        b, t, n, _ = stack.shape
        weights = self.router(stack.flatten(2)).view(b, t, 2, n)
        mixed = torch.einsum("btkn,btnd->btkd", weights, stack)
        mixed = mixed * (_rms(current).unsqueeze(2) / _rms(mixed).clamp_min(1e-6))
        # Read the trained solve only: the probe's solves and the validation
        # swap run without gradient and would overwrite it. Within the solve,
        # the last call is the loop that carries gradient.
        if self.training and torch.is_grad_enabled():
            self._read(weights, mixed, current)
        return mixed[:, :, 0], mixed[:, :, 1]

    @torch.no_grad()
    def _read(self, weights: Tensor, mixed: Tensor, current: Tensor) -> None:
        w = weights.detach().float()  # [B, T, 2, n]
        self._weights = w.mean(dim=(0, 1))  # [2, n]
        share = w[..., 1:].abs().sum(-1) / w.abs().sum(-1).clamp_min(1e-12)
        opposed = (w[..., 0] * w[..., 1] < 0).float()
        own_state = current.detach().float().unsqueeze(2)  # [B, T, 1, D]
        shift = (mixed.detach().float() - own_state).norm(dim=-1) / own_state.norm(
            dim=-1
        ).clamp_min(1e-12)  # [B, T, 2]
        self._readings = torch.stack(
            [
                share.mean(dim=(0, 1)),
                opposed.mean(dim=(0, 1)),
                shift.mean(dim=(0, 1)),
            ]
        )  # [READINGS, 2]: one row per reading, (keys, values)

    def training_metrics(self) -> dict:
        if self._readings is None:
            return {}
        r, w = self._readings.tolist(), self._weights.tolist()
        out = {}
        for j, kind in enumerate(("k", "v")):
            for i in range(self.sources):
                out[f"source_mixing_weight{i}_{kind}"] = w[j][i]
            for i, name in enumerate(self.READINGS):
                out[f"source_mixing_{name}_{kind}"] = r[i][j]
        return out


class LoopHistoryMixing(KVSourceMixing):
    """The layer's own input now and on the previous ``history`` loops of the solve.

    In a recurrent loop every pass runs the same layer, so its bank entries are
    its inputs at successive loops. Near a fixed point the differences between
    them shrink along the loop's slowest directions, so a mix that takes their
    difference reads which way the answer is still settling. Stored detached by
    default: under a Jacobian-free solve only the last loop carries gradient,
    and the earlier loops' graphs are already freed.
    """

    def __init__(self, config, history: int = 2, detach: bool = True) -> None:
        super().__init__(config, sources=history + 1, detach=detach)
        self.history = history

    def extra_repr(self) -> str:
        return f"history={self.history}, detach={self.detach}"

    def source_labels(self) -> List[str]:
        return ["this loop"] + [
            f"{i} loop{'s' if i > 1 else ''} back" for i in range(1, self.sources)
        ]

    def keep(self) -> Optional[int]:
        return self.history

    def select(self, current: Tensor) -> List[Optional[Tensor]]:
        prior = self.bank.of(self) if self.bank is not None else []
        recent = list(reversed(prior))[: self.history]  # most recent first
        return recent + [None] * (self.history - len(recent))


def mixing_layers(root: nn.Module) -> Iterator[KVSourceMixing]:
    for module in root.modules():
        if isinstance(module, KVSourceMixing):
            yield module


def begin_solve(layers: Iterable[KVSourceMixing]) -> None:
    """Give ``layers`` (e.g. ``mixing_layers(root)``) one empty bank for a new solve."""
    bank = SourceBank()
    for module in layers:
        module.bank = bank


@contextmanager
def sources_swapped(root: nn.Module):
    """Replace every other source with the layer's own input, for one block."""
    layers = list(mixing_layers(root))
    for module in layers:
        module.swapped = True
    try:
        yield bool(layers)
    finally:
        for module in layers:
            module.swapped = False


def no_mixing(config) -> None:
    """Each layer's keys and values come from its own input alone."""
    return None


registry.declare(
    "kv_mixing",
    title="K/V source mixing",
    doc=(
        "Keys and values built from a learned, signed mix of several hidden states "
        "instead of the layer's own input alone (WhiteMatter, arXiv:2608.18486). A "
        "profile chooses the states. Needs plain ``self_attention`` and the "
        "sequential decoder, which clears the source bank at every solve."
    ),
    entries={
        "none": no_mixing,
        "loop_history": Entry(
            partial(LoopHistoryMixing, history=2),
            (
                "The layer's own input at the current loop and at the two before it, "
                "so every loop of a recurrent solve reads a different set of three. "
                "Earlier loops are stored detached."
            ),
        ),
    },
)
