"""Ladders: computation a position can buy in steps.

A module that can do more or less for each position, at a cost, describes the extra
work as a ladder of rungs. Every rung needs the ones below it. An effort market
(praxis/fast_weights/hinge_weights/effort.py) finds the ladders in a decoder, learns from
its stored support vectors what each rung is worth to whom, and orders.

To put something up for sale, inherit :class:`Ladder` beside ``nn.Module``, name it in
``ladder``, give ``rungs`` and ``price_list``, and do the work when ``pending`` says
so. Modules that share a name are sold as one. With nobody selling, a module does all
its work on every call.
"""

from typing import Any, Iterator, List, Optional, Tuple

from torch import Tensor, nn


class Ladder:
    """Work for sale. An order is carried out once, by the next call. What it found is
    kept (``shelf``) and used by every later call of the solve, until the next order.
    The gradient reaches only the latest purchase: an older one stays on the shelf
    detached, or the solve would hold the graph of every loop that bought."""

    ladder: str = ""
    rungs: int = 0
    # Between ``open_sale`` and ``close_sale`` only ordered work is done.
    on_sale: bool = False
    # ``[B, T]`` rungs ordered for the next call. 0 keeps what is on the shelf.
    pending: Optional[Tensor] = None
    shelf: Any = None
    # ``[B, T, D]``: what the stored support vectors answered each position at the last
    # sale. A module may let it steer what its purchases look for.
    advice: Optional[Tensor] = None
    # Probe: the most rungs anyone may have.
    limit: Optional[int] = None
    # Multiplications per position that the free part takes in every loop, beyond the
    # module's own matrices.
    standing_work: float = 0.0

    def price_list(self, valid: Tensor, docs: Optional[Tensor]) -> Tensor:
        """Multiplications each rung takes at each position, ``[B, T, rungs]``. 0 where
        a rung has nothing to do."""
        raise NotImplementedError

    def open_sale(self) -> None:
        self.on_sale, self.pending, self.shelf = True, None, None
        self.advice = None

    def close_sale(self) -> None:
        self.on_sale, self.pending, self.shelf = False, None, None
        self.advice = None

    def order(self, bought: Tensor) -> None:
        self.pending = bought

    def set_aside(self) -> Tuple[Any, Any]:
        return self.pending, self.shelf

    def put_back(self, kept: Tuple[Any, Any]) -> None:
        self.pending, self.shelf = kept


def ladders(root: nn.Module) -> Iterator[Ladder]:
    for module in root.modules():
        if isinstance(module, Ladder):
            yield module


def by_name(modules) -> List[Tuple[str, List[Ladder]]]:
    """``[(name, modules)]``, in order of appearance."""
    groups: dict = {}
    for module in modules:
        groups.setdefault(module.ladder, []).append(module)
    for name, group in groups.items():
        if len({module.rungs for module in group}) > 1:
            raise ValueError(f"the modules selling {name!r} disagree on its rungs")
    return list(groups.items())
