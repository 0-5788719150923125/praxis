"""Groups of states that resemble each other, and what was learned in each.

A group holds averages over the positions that joined it: their state, the correction
made there and how much worse than expected they were predicted. It also counts them. Two positions resemble each other when their whitened states
(praxis/fast_weights/enclave.py) point the same way.

**Join.** A position joins the nearest group, and the group's averages move toward it.
Every forward fades the counts by ``DECAY``, so a group follows the model as it changes,
and one that nobody joins is slowly forgotten.

**Read.** A reader sees the groups near it through a softmax of fixed sharpness,
``2 sqrt(dim)`` times the cosine. Each group's say is ``n / (n + PRIOR)`` of its average,
so one that rests on a few positions says little.
"""

from typing import NamedTuple, Optional, Tuple

import torch
from torch import Tensor, nn

from praxis.fast_weights.base import DECAY
from praxis.fast_weights.cluster_weights.smeans import nearest

# Positions' worth of doubt about a new group.
PRIOR = 4.0
# Rows of readers compared at once.
ROWS = 4096


class Members(NamedTuple):
    """Positions and what was learned there, one row each."""

    place: Tensor  # [N, D], the whitened state, unit length
    state: Tensor  # [N, D]
    correction: Tensor  # [N, D]
    surprise: Tensor  # [N], how much worse than expected it was predicted


class Told(NamedTuple):
    """What the groups near a reader say, one row per reader."""

    correction: Tensor  # [N, D]
    surprise: Tensor  # [N]
    crowd: Tensor  # [N], the log of one plus the positions behind it


class Groups(nn.Module):
    """``count`` groups over states of width ``dim``. Buffers only: no gradient.
    ``saved``: whether checkpoints hold them."""

    def __init__(self, dim: int, count: int, saved: bool = True) -> None:
        super().__init__()
        self.dim, self.count = dim, count
        self.register_buffer("size", torch.zeros(count), saved)
        self.register_buffer("state", torch.zeros(count, dim), saved)
        self.register_buffer("correction", torch.zeros(count, dim), saved)
        self.register_buffer("surprise", torch.zeros(count), saved)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, groups={self.count}, decay={DECAY}"

    @property
    def formed(self) -> bool:
        return bool(self.size.sum() > 0)

    def places(self, enclave: nn.Module) -> Tensor:
        """Where each group stands now, whitened as the readers are, ``[K, D]``."""
        return enclave.whiten(self.state)

    def shares(self, place: Tensor, centers: Tensor) -> Tensor:
        """How much each reader sees of each group, ``[..., K]``."""
        scores = 2.0 * self.dim**0.5 * place.float() @ centers.t()
        return scores.masked_fill(self.size <= 0, float("-inf")).softmax(-1)

    def says(self) -> Tuple[Tensor, Tensor]:
        """Each group's correction ``[K, D]`` and surprise ``[K]``, less its doubt."""
        size = self.size.float()
        sure = size / (size + PRIOR)
        return sure.unsqueeze(-1) * self.correction.float(), sure * self.surprise

    def recall(self, place: Tensor, centers: Tensor, shift: int = 0) -> "Told":
        """What each row of ``place`` is told. ``shift`` hands it what a group that many
        places along says, in place of the one it chose."""
        correction, surprise = self.says()
        crowd = self.size.float().log1p()
        says = torch.cat([correction, surprise.unsqueeze(-1), crowd.unsqueeze(-1)], -1)
        says = says.roll(shift, 0)
        told = [self.shares(rows, centers) @ says for rows in place.split(ROWS)]
        told = torch.cat(told)
        return Told(told[:, :-2], told[:, -2], told[:, -1])

    @torch.no_grad()
    def join(self, members: Members, centers: Tensor, fade: float = DECAY) -> None:
        """Add ``members`` to the groups nearest them. With ``fade`` 0 the groups hold
        these members and nothing else."""
        label = nearest(members.place, centers)[0]
        before = fade * self.size.float()
        size = before.index_add(0, label, torch.ones_like(members.surprise))
        for name in ("state", "correction", "surprise"):
            kept = getattr(self, name).float()
            total = torch.zeros_like(kept).index_add_(0, label, getattr(members, name))
            shape = (-1,) + (1,) * (kept.dim() - 1)
            mean = (before.view(shape) * kept + total) / size.clamp_min(1e-12).view(
                shape
            )
            moved = torch.where(size.view(shape) > 0, mean, kept)
            getattr(self, name).copy_(moved)
        self.size.copy_(size)

    @torch.no_grad()
    def become(self, other: "Groups") -> None:
        for mine, theirs in zip(self.buffers(), other.buffers()):
            mine.copy_(theirs)


class Recent:
    """The last ``room`` positions, in half precision, outside the model's state: they are
    not saved, sent between processes or copied with the model."""

    def __init__(self, dim: int, room: int) -> None:
        self.dim, self.room = dim, room
        self.held = 0
        self._next = 0
        self._rows: Optional[Tensor] = None

    def __deepcopy__(self, memo) -> "Recent":
        return Recent(self.dim, self.room)

    def __getstate__(self):
        return {"dim": self.dim, "room": self.room}

    def __setstate__(self, state) -> None:
        self.__init__(**state)

    def add(self, members: Members) -> None:
        columns = [members.state, members.correction, members.surprise.unsqueeze(-1)]
        rows = torch.cat(columns, -1)[-self.room :]
        if self._rows is None or self._rows.device != rows.device:
            half = torch.float16 if rows.is_cuda else torch.float32
            self._rows = rows.new_empty((self.room, rows.shape[1]), dtype=half)
            self.held = self._next = 0
        slot = (self._next + torch.arange(len(rows), device=rows.device)) % self.room
        self._rows[slot] = rows.to(self._rows.dtype)
        self._next = (self._next + len(rows)) % self.room
        self.held = min(self.held + len(rows), self.room)

    def take(self, enclave: nn.Module, count: Optional[int] = None) -> Members:
        """All of them, or ``count`` drawn at random, whitened as the enclave does now."""
        rows = self._rows[: self.held]
        if count is not None and count < self.held:
            rows = rows[torch.randint(self.held, (count,), device=rows.device)]
        rows = rows.float()
        state = rows[:, : self.dim]
        return Members(
            enclave.whiten(state), state, rows[:, self.dim : -1], rows[:, -1]
        )


def recall_each(place: Tensor, store: Members, sharpness: float) -> Tensor:
    """The correction each row of ``place`` would read from ``store`` member by member,
    by the rule the groups are read by."""
    told = [
        (sharpness * rows.float() @ store.place.t()).softmax(-1) @ store.correction
        for rows in place.split(512)
    ]
    return torch.cat(told)
