"""A witness: a record of the model's write decisions that the optimizer cannot touch.

Each graded position leaves testimony: the write weight every head gave it (one
weight where the heads share it) and the cosine gap between the true next input and the best input already seen.
The witness holds a constellation of ``points`` in that space. It starts from
noise, and it moves only by running averages taken in the forward pass (the
moving-average codebook of VQ-VAE, which is k-means run online), never by
gradient. Points that stop winning testimony are restarted on a random piece of
it, so the constellation is drawn coarse from noise and refined to the shape the
decisions actually take.

The model reads the witness through one learned map, and through nothing else:
the testimony is detached and the constellation is a buffer, so no gradient
reaches either. The model can learn what the record means; it cannot change
what the record says. This is the stop-gradient branch of a Siamese pair
(SimSiam, BYOL's target network): the branch the optimizer cannot move.

What each position reads, once the grade of the positions before it is known:

* the soft code of the position just before it: a continuous ``points``-sized
  assignment of its testimony to the constellation, the softmax of negative
  squared distances over the witness's own spread;
* the running mean of the codes of every earlier position in its document:
  the record of how the document has gone so far.

Both arrive through a learned map that starts at zero. The constellation is
updated once per trained forward, after the solve, from the exit loop's
testimony, so it is one fixed function inside a solve and the solve keeps its
fixed point.

The Siamese comparison itself: the same constellation encodes the testimony of
consecutive loops, and the distance between the two codes is whether a
position's decision is still changing. It is read out by loop, never fed back.

Under data parallel training every rank uses rank 0's constellation: the wrapper
broadcasts buffers at each forward.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.fast_weights.base import DECAY


class Witness(nn.Module):
    """A constellation over the write decisions, read by the model through one map.

    Args:
        testimony_dim: size of one position's testimony.
        dim: hidden size the read lands in.
        points: number of constellation points (the code's size).
    """

    def __init__(self, testimony_dim: int, dim: int, points: int = 16) -> None:
        super().__init__()
        self.points = points
        noise = torch.randn(
            points, testimony_dim, generator=torch.Generator().manual_seed(0xC0DE)
        )
        self.register_buffer("centers", noise)
        self.register_buffer("counts", torch.zeros(points))
        self.register_buffer("sums", torch.zeros(points, testimony_dim))
        self.register_buffer("spread", torch.ones(1))
        self.read = nn.Linear(2 * points, dim, bias=False)
        nn.init.zeros_(self.read.weight)
        # Probe: each row reads another row's record.
        self.shuffled = False
        self._pending: Optional[Tuple[Tensor, Tensor]] = None
        self._first: Optional[Tensor] = None
        self._previous: Optional[Tensor] = None
        self._drift: List[Tensor] = []
        self._read_size: Optional[Tensor] = None
        self._readings: Dict[str, float] = {}

    def extra_repr(self) -> str:
        return f"points={self.points}, testimony={self.centers.shape[1]}, decay={DECAY}"

    def encode(self, testimony: Tensor) -> Tensor:
        """``[..., testimony_dim]`` to a soft code ``[..., points]``."""
        distance = (testimony.unsqueeze(-2) - self.centers).pow(2).sum(-1)
        return torch.softmax(-distance / self.spread.clamp_min(1e-6), dim=-1)

    def forward(
        self,
        testimony: Tensor,
        graded: Tensor,
        readable: Tensor,
        hidden_states: Tensor,
        record: bool,
    ) -> Tensor:
        """The witness's read for every position, ``[B, T, dim]``.

        ``testimony`` [B, T-1, d] and ``graded`` [B, T-1] are per graded
        position; ``readable`` [B, T, T-1] says which earlier positions each
        position may read."""
        testimony = testimony.detach().float()
        graded_f = graded.float()
        code = self.encode(testimony) * graded_f.unsqueeze(-1)  # [B, T-1, K]
        if self.shuffled:
            code = (
                code.roll(1, dims=0) * graded_f.unsqueeze(-1)
                if code.shape[0] > 1
                else torch.zeros_like(code)
            )
        latest = F.pad(code, (0, 0, 1, 0))  # position t reads position t - 1's code
        reach = readable.float() * graded_f.unsqueeze(1)  # [B, t, s]
        history = (reach @ code) / reach.sum(-1, keepdim=True).clamp_min(1.0)
        weight = self.read.weight
        out = self.read(torch.cat([latest, history], dim=-1).to(weight.dtype))
        if record:
            self._observe(code, graded_f, testimony, graded, out, hidden_states)
        return out.to(hidden_states.dtype)

    @torch.no_grad()
    def _observe(
        self,
        code: Tensor,
        graded_f: Tensor,
        testimony: Tensor,
        graded: Tensor,
        out: Tensor,
        hidden_states: Tensor,
    ) -> None:
        count = graded_f.sum().clamp_min(1.0)
        if self._previous is not None and self._previous.shape == code.shape:
            # Total variation between this loop's code and the last loop's.
            change = 0.5 * (code - self._previous).abs().sum(-1)
            self._drift.append((change * graded_f).sum() / count)
        if self._first is None:
            self._first = code
        self._previous = code
        self._pending = (testimony, graded)
        self._read_size = (
            out.detach().float().norm()
            / hidden_states.detach().float().norm().clamp_min(1e-12)
        )

    def release(self) -> None:
        """Update the constellation from the trained solve's exit loop, and read it out."""
        if self._pending is not None:
            testimony, graded = self._pending
            first, last = self._first, self._previous
            readings = self._update(testimony[graded])
            g = graded.float()
            change = 0.5 * (last - first).abs().sum(-1)
            readings["witness_drift_exit"] = float(
                (change * g).sum() / g.sum().clamp_min(1.0)
            )
            for k, value in enumerate(
                torch.stack(self._drift).tolist() if self._drift else []
            ):
                readings[f"witness_drift_l{k + 1}"] = value
            readings["witness_read_size"] = float(self._read_size)
            self._readings = readings
        self._pending = self._first = self._previous = self._read_size = None
        self._drift = []

    @torch.no_grad()
    def _update(self, testimony: Tensor) -> Dict[str, float]:
        if testimony.shape[0] == 0:
            return {}
        testimony = testimony.to(self.centers.dtype)
        distance = torch.cdist(testimony, self.centers).pow(2)
        nearest = distance.argmin(-1)
        assign = F.one_hot(nearest, self.points).to(testimony.dtype)
        first = bool(self.counts.sum() == 0)
        self.counts.mul_(DECAY).add_(assign.sum(0), alpha=1 - DECAY)
        self.sums.mul_(DECAY).add_(assign.t() @ testimony, alpha=1 - DECAY)
        old = self.centers.clone()
        won = self.counts > 0
        self.centers[won] = self.sums[won] / self.counts[won].unsqueeze(-1)
        # Restart the points that win almost nothing on random testimony.
        total = self.counts.sum()
        dead = self.counts < total / (10 * self.points)
        restarts = int(dead.sum())
        if restarts:
            pick = torch.randint(
                0, testimony.shape[0], (restarts,), device=testimony.device
            )
            self.centers[dead] = testimony[pick]
            self.counts[dead] = total / self.points
            self.sums[dead] = self.centers[dead] * self.counts[dead].unsqueeze(-1)
        # The spread is measured against the updated constellation; the first
        # one replaces the placeholder, since noise says nothing about testimony.
        measured = torch.cdist(testimony, self.centers).pow(2).min(-1).values.mean()
        if first:
            self.spread.fill_(float(measured))
        else:
            self.spread.mul_(DECAY).add_(measured, alpha=1 - DECAY)
        share = self.counts / self.counts.sum().clamp_min(1e-12)
        usage = torch.exp(-(share * share.clamp_min(1e-12).log()).sum()) / self.points
        movement = (self.centers - old).norm(dim=-1).mean() / old.norm(
            dim=-1
        ).mean().clamp_min(1e-12)
        return {
            "witness_usage": float(usage),
            "witness_spread": float(self.spread),
            "witness_movement": float(movement),
            "witness_restarts": float(restarts),
        }

    def get_metrics(self) -> Dict[str, float]:
        return dict(self._readings)
