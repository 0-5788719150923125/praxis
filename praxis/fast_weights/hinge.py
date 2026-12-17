"""Fast weights written by the positions the model got wrong.

At every loop of the solve, each position ``s`` predicts the next position's
input from its state, and the prediction is graded the moment the answer is
known. The answer ``x_{s+1}`` is the decoder input one position later, which
position ``s + 1`` has already read, so grading it is causal at inference too.
The candidates are every input the position has seen (``x_j`` for ``j <= s``)
plus the true next one. Each position gets a write weight ``w_s`` from its
grade (``grade``):

* ``hinge``: the multi-class hinge::

      m_s = tau * (cos(p_s, x_{s+1}) - max_{j <= s} cos(p_s, x_j))
      w_s = max(0, 1 - m_s)

  A position predicted with margin to spare writes nothing. Only the positions
  inside the margin, the support vectors of the prefix, write.

* ``tempered``: the slope of cross-entropy over the same candidates, one
  temperature per head::

      w_{s,h} = 1 - softmax_j(tau_h * cos(p_s, x_j))[s + 1]

  As ``tau_h`` grows, the softmax collapses onto the best candidate and
  ``w_{s,h}`` becomes 0 for a position whose true next input wins and 1 for
  one whose does not: the hinge at margin zero. As ``tau_h`` shrinks, every
  position writes almost equally. Each head learns where it sits between the
  two, so how selective a head's memory is becomes something the model decides.

Each write stores the correction ``x_{s+1} - p_s`` under a key from the state,
and every later position ``t`` reads the corrections back through its query::

    r_t = sum_{s < t} w_s (q_t . k_s) e_s / (1 + sum_{s < t} w_s)
    block input <- block input + O r_t

The grade is never a training loss. It decides, inside the forward pass, which
positions write and how much. The training loss reaches the predictor, the
temperatures, the keys and the queries only through what the writes do to the
answer, as in test-time training, whose inner loss is also shaped by the outer
one.

``O`` starts at zero, so an untrained model is exactly the model without the
memory. The read is a function of the current state alone, so a solved loop
keeps a true fixed point. Every temperature starts at ``sqrt(hidden_size)``,
the scale attention puts on a dot product, so heads that end apart moved there.

Routing (``routing``):

* ``all``: every head stores every write.
* ``hashed``: each write goes to one head, chosen by a fixed random hash of its
  target: the head whose random direction ``x_{s+1}`` lies closest to, as in
  locality-sensitive hashing. Similar targets share a head, and the heads
  carry uneven loads. Nothing learns the hash.

Witness (``witness``, a number of points; 0 = none): the write decisions are
also recorded in a constellation the optimizer cannot touch, and the model
reads that record (praxis/fast_weights/witness.py). Each position's testimony
is its per-head write weights before routing and its cosine gap.

Writes and reads stay inside one packed document (``block_ids``) and skip
padding (``valid``).
"""

import math
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.fast_weights.witness import Witness

_ROUTINGS = ("all", "hashed")
_GRADES = ("hinge", "tempered")
_QUARTERS = 4


class HingeFastWeights(nn.Module):
    """Corrections written by the positions the model got wrong, read by later ones.

    Args:
        config: model config; reads ``hidden_size`` and ``num_heads``.
        routing: ``all`` or ``hashed`` (see the module docstring).
        grade: ``hinge`` or ``tempered`` (see the module docstring).
        witness: constellation points of the witness; 0 builds none.
    """

    def __init__(
        self, config: Any, routing: str = "all", grade: str = "hinge", witness: int = 0
    ) -> None:
        super().__init__()
        if routing not in _ROUTINGS:
            raise ValueError(f"routing must be one of {_ROUTINGS}, got {routing!r}")
        if grade not in _GRADES:
            raise ValueError(f"grade must be one of {_GRADES}, got {grade!r}")
        dim = config.hidden_size
        heads = config.num_heads
        if dim % heads:
            raise ValueError(
                f"hidden_size {dim} must divide into num_heads {heads} for the fast "
                "weights' heads"
            )
        self.dim, self.heads = dim, heads
        self.routing, self.grade = routing, grade
        self.predict = nn.Linear(dim, dim, bias=False)
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.output.weight)
        # tau = exp(log_scale): one for the hinge, one per head when tempered.
        self.log_scale = nn.Parameter(
            torch.full((heads if grade == "tempered" else 1,), 0.5 * math.log(dim))
        )
        if routing == "hashed":
            planes = torch.randn(
                heads, dim, generator=torch.Generator().manual_seed(0x5EED)
            )
            self.register_buffer("planes", planes)
        self.witness = Witness(heads + 1, dim, points=witness) if witness else None
        # Probes: ``off`` drops the read; ``unhashed`` routes every write to
        # every head; ``pooled`` gives every head the heads' mean temperature.
        self.off = False
        self.unhashed = False
        self.pooled = False
        self._input: Optional[Tensor] = None
        self._valid: Optional[Tensor] = None
        self._block_ids: Optional[Tensor] = None
        self._loops: List[Tensor] = []
        self._readings: Dict[str, float] = {}

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, heads={self.heads}, routing={self.routing}, "
            f"grade={self.grade}"
        )

    def begin(
        self,
        inputs: Tensor,
        valid: Optional[Tensor] = None,
        block_ids: Optional[Tensor] = None,
    ) -> None:
        """Hold this forward's decoder input (the targets), padding and documents."""
        self._input = inputs.detach()
        shape = inputs.shape[:2]
        self._valid = valid if valid is not None and valid.shape == shape else None
        self._block_ids = (
            block_ids if block_ids is not None and block_ids.shape == shape else None
        )
        self._loops = []

    def release(self) -> None:
        """Drop the forward's tensors; keep the trained solve's readings."""
        if self._loops:
            self._readings = self._summarize(torch.stack(self._loops).tolist())
        if self.witness is not None:
            self.witness.release()
        self._input = self._valid = self._block_ids = None
        self._loops = []

    def _temperatures(self) -> Tensor:
        scale = self.log_scale
        if self.pooled:
            scale = scale.mean().expand_as(scale)
        return scale.exp()

    def forward(self, hidden_states: Tensor) -> Tensor:
        targets = self._input
        if targets is None or self.off:
            return hidden_states
        if targets.shape != hidden_states.shape:
            raise ValueError(
                "fast_weights grades each position against the decoder input one "
                "position later, so the sequence cannot change length inside the "
                f"loop (got state {tuple(hidden_states.shape)} against input "
                f"{tuple(targets.shape)})."
            )
        batch, length, dim = hidden_states.shape
        if length < 2:
            return hidden_states
        device = hidden_states.device
        heads, head_dim = self.heads, dim // self.heads

        valid = self._valid
        if valid is None:
            valid = torch.ones(batch, length, dtype=torch.bool, device=device)
        valid = valid.to(device=device, dtype=torch.bool)
        docs = self._block_ids
        same_doc = (
            torch.ones(batch, length, length, dtype=torch.bool, device=device)
            if docs is None
            else docs.unsqueeze(2) == docs.unsqueeze(1)
        )  # [B, T, T]
        position = torch.arange(length, device=device)

        # Grade: position s against the true next input and every input it has seen.
        guess = F.normalize(self.predict(hidden_states), dim=-1)  # p_s
        answer = F.normalize(targets.to(guess.dtype), dim=-1)  # x_j
        similarity = (guess @ answer.transpose(1, 2))[:, :-1]  # [B, s, j], s < T-1
        seen = (position[:-1].view(1, -1, 1) >= position.view(1, 1, -1)) & same_doc[
            :, :-1
        ]
        seen = seen & valid.unsqueeze(1)  # [B, s, j]
        graded = (
            valid[:, :-1]
            & valid[:, 1:]
            & torch.diagonal(same_doc, offset=1, dim1=1, dim2=2)
        )  # s has a next input in its own document
        graded_f = graded.to(guess.dtype)
        true_next = torch.diagonal(similarity, offset=1, dim1=1, dim2=2)  # [B, T-1]
        best_seen = similarity.masked_fill(~seen, float("-inf")).amax(-1)
        best_seen = torch.where(graded, best_seen, torch.zeros_like(best_seen))
        hit = (true_next > best_seen) & graded
        tau = self._temperatures().to(guess.dtype)
        if self.grade == "hinge":
            margin = tau * (true_next - best_seen)
            weight = F.relu(1.0 - margin) * graded_f  # [B, T-1]
            weight = weight.unsqueeze(-1).expand(batch, length - 1, heads)
        else:
            candidates = seen | (
                position[1:].view(1, -1, 1) == position.view(1, 1, -1)
            )  # the seen inputs and the true next one
            logits = tau.view(1, -1, 1, 1) * similarity.unsqueeze(1)  # [B, H, s, j]
            logits = logits.masked_fill(~candidates.unsqueeze(1), float("-inf"))
            log_p = logits.log_softmax(-1)
            index = position[1:].view(1, 1, -1, 1).expand(batch, heads, length - 1, 1)
            p_true = log_p.gather(-1, index).squeeze(-1).exp()  # [B, H, T-1]
            weight = (1.0 - p_true).permute(0, 2, 1) * graded_f.unsqueeze(-1)
        decision = weight  # [B, T-1, H], before routing: the witness's testimony
        if self.routing == "hashed" and not self.unhashed:
            head = (answer[:, 1:].detach() @ self.planes.to(answer.dtype).t()).argmax(-1)
            weight = weight * F.one_hot(head, heads).to(weight.dtype)
        weight = weight.permute(0, 2, 1)  # [B, H, T-1]

        # Write: the correction, keyed by the state.
        correction = (answer[:, 1:] - guess[:, :-1]).view(
            batch, length - 1, heads, head_dim
        )
        keys = F.normalize(
            self.key(hidden_states[:, :-1]).view(batch, length - 1, heads, head_dim),
            dim=-1,
        )
        queries = F.normalize(
            self.query(hidden_states).view(batch, length, heads, head_dim), dim=-1
        )

        # Read: position t sees the writes of s < t in its own document.
        readable = (position[:-1].view(1, 1, -1) < position.view(1, -1, 1)) & same_doc[
            :, :, :-1
        ]  # [B, t, s]
        mass = weight.unsqueeze(2) * readable.unsqueeze(1).to(weight.dtype)  # [B,H,t,s]
        affinity = torch.einsum("bthd,bshd->bhts", queries, keys)
        mix = affinity * mass / (1.0 + mass.sum(-1, keepdim=True))
        read = torch.einsum("bhts,bshd->bthd", mix, correction).reshape(
            batch, length, dim
        )
        shift = self.output(read).to(hidden_states.dtype)

        # The trained solve only; every loop there has a graph, so the calls
        # are the solve's loops in order.
        record = self.training and torch.is_grad_enabled()
        if self.witness is not None:
            testimony = torch.cat(
                [decision, (true_next - best_seen).unsqueeze(-1)], dim=-1
            )
            shift = shift + self.witness(
                testimony, graded, readable, hidden_states, record
            )
        if record:
            self._record(weight, hit, graded, seen, shift, hidden_states)
        return hidden_states + shift

    @torch.no_grad()
    def _record(
        self,
        weight: Tensor,
        hit: Tensor,
        graded: Tensor,
        seen: Tensor,
        shift: Tensor,
        hidden_states: Tensor,
    ) -> None:
        """One loop's readings as one flat tensor (read back once per forward):
        hit rate, chance, read size, support share, head load, then per head the
        mean write weight and the effective writers, then per quarter of the
        sequence the mean write weight."""
        weight = weight.float()  # [B, H, T-1]
        graded_f = graded.float()  # [B, T-1]
        count = graded_f.sum().clamp_min(1.0)
        # Chance that the true next input beats every seen one: 1 / candidates.
        candidates = seen.sum(-1).float() + 1.0
        per_head = weight.sum(dim=(0, 2))  # write mass per head
        # Effective writers: (sum w)^2 / (n sum w^2), 1 = every position writes
        # equally, 1/n = one position writes everything.
        mean_head = per_head / count
        writers_head = per_head.pow(2) / (
            count * weight.pow(2).sum(dim=(0, 2)).clamp_min(1e-12)
        )
        quarter = (
            torch.arange(weight.shape[-1], device=weight.device)
            * _QUARTERS
            // max(weight.shape[-1], 1)
        )
        by_quarter = []
        for q in range(_QUARTERS):
            mask = graded_f * (quarter == q).float().unsqueeze(0)
            by_quarter.append(
                (weight.mean(1) * mask).sum() / mask.sum().clamp_min(1.0)
            )
        self._loops.append(
            torch.cat(
                [
                    torch.stack(
                        [
                            (hit.float()).sum() / count,
                            (graded_f / candidates).sum() / count,
                            shift.float().norm()
                            / hidden_states.detach().float().norm().clamp_min(1e-12),
                            ((weight > 0).float().mean(1) * graded_f).sum() / count,
                            per_head.max() * self.heads / per_head.sum().clamp_min(1e-12),
                        ]
                    ),
                    mean_head,
                    writers_head,
                    torch.stack(by_quarter),
                ]
            )
        )

    def _summarize(self, loops: List[List[float]]) -> Dict[str, float]:
        heads = self.heads

        def unpack(row: List[float]) -> Dict[str, Any]:
            return {
                "hit_rate": row[0],
                "hit_chance": row[1],
                "read_size": row[2],
                "support_share": row[3],
                "head_load": row[4],
                "write": row[5 : 5 + heads],
                "writers": row[5 + heads : 5 + 2 * heads],
                "quarters": row[5 + 2 * heads :],
            }

        first, exit_ = unpack(loops[0]), unpack(loops[-1])
        readings = {
            "hit_rate": exit_["hit_rate"],
            "hit_chance": exit_["hit_chance"],
            "read_size": exit_["read_size"],
            "write_first": sum(first["write"]) / heads,
            "write_exit": sum(exit_["write"]) / heads,
            "writers_first": sum(first["writers"]) / heads,
            "writers_exit": sum(exit_["writers"]) / heads,
        }
        for h in range(heads):
            readings[f"writers_h{h}"] = exit_["writers"][h]
            readings[f"write_h{h}"] = exit_["write"][h]
        for q, value in enumerate(exit_["quarters"], start=1):
            readings[f"write_q{q}"] = value
        for k, row in enumerate(loops):
            readings[f"writers_l{k}"] = sum(unpack(row)["writers"]) / heads
        if self.grade == "hinge":
            readings["support_share"] = exit_["support_share"]
        if self.routing == "hashed":
            readings["head_load"] = exit_["head_load"]
        return readings

    def get_metrics(self) -> Dict[str, float]:
        if not self._readings:
            return {}
        metrics = {f"fast_weights/{key}": value for key, value in self._readings.items()}
        tau = self.log_scale.detach().float().exp().tolist()
        if self.grade == "tempered":
            for h, value in enumerate(tau):
                metrics[f"fast_weights/temperature_h{h}"] = value
        else:
            metrics["fast_weights/scale"] = tau[0]
        if self.witness is not None:
            for key, value in self.witness.get_metrics().items():
                metrics[f"fast_weights/{key}"] = value
        return metrics
