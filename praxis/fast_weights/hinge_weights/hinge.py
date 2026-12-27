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

* ``ranked``: the share of the seen inputs that beat the true next one, graded by
  a predictor the training loss cannot reach (praxis/fast_weights/enclave.py).
  The weight is the same for every head and nothing about it is learned by
  gradient. The enclave also hands the model a forecast of its verdict, the
  verdict's surprise and the agreement among the corrections each head reads.

Each write stores the correction ``x_{s+1} - p_s`` under a key from the state,
and every later position ``t`` reads the corrections back through its query::

    r_t = sum_{s < t} w_s (q_t . k_s) e_s / (1 + sum_{s < t} w_s)
    block input <- block input + O r_t

The grade is never a training loss. It decides, inside the forward pass, which
positions write and how much. Outside ``ranked``, the training loss reaches the predictor, the
temperatures, the keys and the queries only through what the writes do to the
answer, as in test-time training, whose inner loss is also shaped by the outer
one.

``O`` starts at zero, so an untrained model is exactly the model without the
memory. The read is a function of the current state alone, so a solved loop
keeps a true fixed point. Every temperature starts at ``sqrt(hidden_size)``,
the scale attention puts on a dot product, so heads that end apart moved there.

Sharp (``sharp``): the sum above takes a little of every correction, and the many that
do not fit drown the few that do. Here a reader picks. Keys and queries are read from
the state as the enclave whitens it and start as the same map, and the read is a
softmax against taking nothing::

    r_t = sum_{s < t} a_ts e_s,   a_t = softmax(tau_h (q_t . k_s - b_h) + log w_s; 0)

A reader with no write closer than ``b_h`` reads next to nothing. ``tau_h`` and ``b_h``
are learned per head and start at ``sqrt(hidden_size)`` and 1/2.

Window (``window``): how much a write counts falls with its age, one learned
width per head::

    g_h(t - s) = exp(-((t - s)^2 - 1) / (2 W_h^2))

and ``w_s`` becomes ``g_h(t - s) w_s`` in the read. A write cannot be read before
it exists, so the window has an instant onset and a decay. The newest write always
counts in full: a head whose width falls to nothing reads only that one, and a
head whose width grows reads everything. Widths start on a ladder, 1, 2, 4 and on.

Routing (``routing``):

* ``all``: every head stores every write.
* ``hashed``: each write goes to one head, chosen by a fixed random hash of its
  target: the head whose random direction ``x_{s+1}`` lies closest to, as in
  locality-sensitive hashing. Similar targets share a head, and the heads
  carry uneven loads. Nothing learns the hash.

Witness (``witness``, a number of points; 0 = none): the write decisions are
also recorded in a constellation the optimizer cannot touch, and the model
reads that record (praxis/fast_weights/hinge_weights/witness.py). Each position's testimony
is its per-head write weights before routing (one weight under ``ranked``, where
the heads share it) and its cosine gap.

Cache (``cache``, a number of sets; 0 = none): the positions that surprised the
enclave most in a document stay behind as one set when it ends, and every later
document can read them (praxis/fast_weights/hinge_weights/cache.py).

Effort (``effort``): the cache's vectors keep what more loops of the solve once
bought, and price the loops for every position that resembles them
(praxis/fast_weights/hinge_weights/effort.py).

Writes and the corrections read back stay inside one packed document (``block_ids``) and skip
padding (``valid``).
"""

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.fast_weights.base import FastWeights
from praxis.fast_weights.hinge_weights.cache import SupportCache
from praxis.fast_weights.hinge_weights.effort import Effort
from praxis.fast_weights.enclave import Enclave
from praxis.fast_weights.hinge_weights.witness import Witness

_ROUTINGS = ("all", "hashed")
_GRADES = ("hinge", "tempered", "ranked")
_QUARTERS = 4


class HingeWeights(FastWeights):
    """Corrections written by the positions the model got wrong, read by later ones.

    Args:
        config: model config; reads ``hidden_size``, ``num_heads`` and the
            vocabulary sizes.
        routing: ``all`` or ``hashed`` (see the module docstring).
        grade: ``hinge``, ``tempered`` or ``ranked`` (see the module docstring).
        window: whether a write's weight falls with its age, one width per head.
        bend: whether each document's misses bend the ranked grader for the rest of
            it (praxis/fast_weights/enclave.py).
        witness: constellation points of the witness; 0 builds none.
        cache: sets of support vectors kept across documents; 0 builds none.
        exchange: whether positions converse with the cache before they read it.
        ghosts: whether what the exchange answers has to beat its own ghosts
            (praxis/fast_weights/hinge_weights/ghosts.py); needs ``exchange``.
        sharp: whether a reader picks the writes that fit it (see the module docstring);
            needs the ``ranked`` grade, whose enclave whitens the state.
        effort: whether positions buy the solve's loops; needs ``exchange`` and the
            equilibrium solve.
        regrade: whether the cache lets go of the set that surprises the enclave
            least now, in place of the cheapest; needs the cache.
        novelty: whether the cache lets go of every member the rest of it can stand
            in for; needs the cache.
        even_writes: whether every write of a document gets the running mean
            verdict, so the enclave decides what the cache admits and nothing about
            how much each write counts; needs the ``ranked`` grade.
        absorb: whether the cache lets go of members the model no longer misses
            (praxis/fast_weights/hinge_weights/absorption.py); needs ``novelty``.
    """

    def __init__(
        self,
        config: Any,
        routing: str = "all",
        grade: str = "hinge",
        window: bool = False,
        bend: bool = False,
        witness: int = 0,
        cache: int = 0,
        exchange: bool = False,
        effort: bool = False,
        ghosts: bool = False,
        sharp: bool = False,
        regrade: bool = False,
        novelty: bool = False,
        even_writes: bool = False,
        absorb: bool = False,
    ) -> None:
        super().__init__()
        if routing not in _ROUTINGS:
            raise ValueError(f"routing must be one of {_ROUTINGS}, got {routing!r}")
        if grade not in _GRADES:
            raise ValueError(f"grade must be one of {_GRADES}, got {grade!r}")
        if bend and grade != "ranked":
            raise ValueError("bend needs the ranked grade, whose grader it bends")
        if cache and grade != "ranked":
            raise ValueError("cache needs the ranked grade, whose surprise fills it")
        if sharp and grade != "ranked":
            raise ValueError("sharp needs the ranked grade, whose enclave whitens")
        if regrade and not cache:
            raise ValueError(
                "regrade chooses which cached set leaves, so it needs cache"
            )
        if even_writes and grade != "ranked":
            raise ValueError(
                "even_writes evens the enclave's verdicts; needs grade ranked"
            )
        if absorb and not novelty:
            raise ValueError("absorb drops members the way novelty does; needs novelty")
        if novelty and not cache:
            raise ValueError(
                "novelty chooses which cached members leave, so it needs cache"
            )
        if ghosts and not (cache and exchange):
            raise ValueError("ghosts need the cache and its exchange")
        if effort and not (cache and exchange):
            raise ValueError("effort needs the cache and its exchange")
        from praxis.halting import solves

        if effort and not solves(config):
            raise ValueError(
                "effort sells the loops of a solve, so it needs an equilibrium "
                f"--halting-type (got {getattr(config, 'halting_type', None)!r})"
            )
        dim = config.hidden_size
        heads = config.num_heads
        if dim % heads:
            raise ValueError(
                f"hidden_size {dim} must divide into num_heads {heads} for the fast "
                "weights' heads"
            )
        self.dim, self.heads = dim, heads
        self.routing, self.grade = routing, grade
        if grade == "ranked":
            self.enclave = Enclave(dim, heads, bend=bend)
        else:
            self.enclave = None
            self.predict = nn.Linear(dim, dim, bias=False)
            # tau = exp(log_scale): one for the hinge, one per head when tempered.
            self.log_scale = nn.Parameter(
                torch.full((heads if grade == "tempered" else 1,), 0.5 * math.log(dim))
            )
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.output.weight)
        self.sharp = sharp
        if sharp:
            self.key.load_state_dict(self.query.state_dict())
            self.log_sharpness = nn.Parameter(torch.full((heads,), 0.5 * math.log(dim)))
            self.bar = nn.Parameter(torch.full((heads,), 0.5))
        # W = exp(log_width), in positions.
        self.log_width = (
            nn.Parameter(torch.arange(heads, dtype=torch.float32) * math.log(2.0))
            if window
            else None
        )
        if routing == "hashed":
            planes = torch.randn(
                heads, dim, generator=torch.Generator().manual_seed(0x5EED)
            )
            self.register_buffer("planes", planes)
        testimony = 2 if grade == "ranked" else heads + 1
        self.witness = Witness(testimony, dim, points=witness) if witness else None
        # A byte-level trunk reports a hash width as vocab_size; the ids are bytes.
        vocab = getattr(config, "byte_vocab_size", None) or config.vocab_size
        offset = getattr(config, "byte_offset", None) if vocab < 512 else None
        self.cache = (
            SupportCache(
                dim, vocab, cache, exchange, offset, ghosts, regrade, novelty, absorb
            )
            if cache
            else None
        )
        if self.cache is not None:
            self.cache.grader = [self.enclave]
        # Built by ``furnish``, once there are layers whose work can be sold.
        self.effort: Optional[Effort] = None
        self._sells = effort
        self._max_loops = config.depth // (config.num_layers or config.depth)
        # Probes: ``off`` drops the read; ``unhashed`` routes every write to
        # every head; ``pooled`` gives every head the heads' mean temperature;
        # ``ungraded`` gives every write the running mean verdict; ``unwindowed``
        # spreads each reader's total over its writes with no regard to age;
        # ``blunt`` reads by the sum where ``sharp`` would pick.
        self.unhashed = False
        self.pooled = False
        self.ungraded = False
        self.even_writes = even_writes
        self.unwindowed = False
        self.blunt = False
        self._loops: List[Tensor] = []
        self._readings: Dict[str, float] = {}

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, heads={self.heads}, routing={self.routing}, "
            f"grade={self.grade}, window={self.log_width is not None}, "
            f"sharp={self.sharp}, even_writes={self.even_writes}, "
            f"cache={self.cache.sets if self.cache is not None else 0}, "
            f"effort={self._sells}"
        )

    def furnish(
        self, layers: Iterable[nn.Module], beside: Iterable[nn.Module] = ()
    ) -> None:
        """The layers one loop of the solve runs, and what the decoder runs beside them.
        Under ``effort`` their ladders go up for sale with the loops."""
        if self._sells:
            signals = 2 + self.heads
            self.effort = Effort(self.cache, self._max_loops, layers, signals, beside)

    def begin(
        self,
        inputs: Tensor,
        valid: Optional[Tensor] = None,
        block_ids: Optional[Tensor] = None,
    ) -> None:
        super().begin(inputs, valid, block_ids)
        self._loops = []
        if self.cache is not None:
            self.cache.begin()
        if self.effort is not None:
            self.effort.begin(inputs, self._valid, self._block_ids)

    def hold_text(
        self, input_ids: Tensor, ends: Tensor, block_ids: Optional[Tensor]
    ) -> None:
        """The text under the positions, for the cache to keep with its sets."""
        if self.cache is not None:
            self.cache.hold_text(input_ids, ends, block_ids)

    def loss(self) -> Optional[Tensor]:
        """The cache's own loss; nothing here trains the grade."""
        return self.cache.loss() if self.cache is not None else None

    def release(self) -> None:
        """Drop the forward's tensors; keep the trained solve's readings."""
        if self._loops:
            self._readings = self._summarize(torch.stack(self._loops).tolist())
        if self.witness is not None:
            self.witness.release()
        if self.enclave is not None:
            self.enclave.release()
        if self.cache is not None:
            self.cache.release()
        super().release()
        self._loops = []

    def _window(self, position: Tensor) -> Tensor:
        """``[H, t, s]``: what a write of position ``s`` counts for at ``t > s``."""
        lag = (position.view(-1, 1) - position[:-1].view(1, -1)).clamp_min(1)
        width = self.log_width.exp().view(-1, 1, 1)
        return torch.exp(-(lag.square() - 1) / (2.0 * width.square()))

    def _temperatures(self) -> Tensor:
        scale = self.log_scale
        if self.pooled:
            scale = scale.mean().expand_as(scale)
        return scale.exp()

    def read(self, hidden_states: Tensor) -> Optional[Tensor]:
        position, valid, same_doc, seen, graded = self.sight(hidden_states)
        batch, length, dim = hidden_states.shape
        if length < 2:
            return None
        heads, head_dim = self.heads, dim // self.heads
        docs = self._block_ids

        # The trained solve only; every loop there has a graph, so the calls
        # are the solve's loops in order.
        record = self.training and torch.is_grad_enabled()

        # Grade: position s against the true next input and every input it has seen.
        answer = F.normalize(self._input.to(self.output.weight.dtype), dim=-1)  # x_j
        grades = None
        if self.enclave is not None:
            grades = self.enclave.grade(hidden_states, answer, seen, graded, record)
            hit, gap = grades.hit, grades.gap
            decision = grades.verdict.unsqueeze(-1)  # the heads share it
            weight = decision.to(answer.dtype).expand(batch, length - 1, heads)
            correction = grades.correction.to(answer.dtype)
        else:
            weight, hit, gap, correction = self._grade_by_gradient(
                hidden_states, answer, seen, graded, position
            )
            decision = weight  # [B, T-1, H], before routing: the witness's testimony
        if self.routing == "hashed" and not self.unhashed:
            head = (answer[:, 1:].detach() @ self.planes.to(answer.dtype).t()).argmax(
                -1
            )
            weight = weight * F.one_hot(head, heads).to(weight.dtype)
        weight = weight.permute(0, 2, 1)  # [B, H, T-1]

        # Write: the correction, keyed by the state.
        place = hidden_states
        if self.sharp:
            place = self.enclave.whiten(hidden_states).to(answer.dtype)
        error = correction.reshape(batch, length - 1, heads, head_dim)
        keys = F.normalize(
            self.key(place[:, :-1]).view(batch, length - 1, heads, head_dim),
            dim=-1,
        )
        queries = F.normalize(
            self.query(place).view(batch, length, heads, head_dim), dim=-1
        )

        # Read: position t sees the writes of s < t in its own document.
        readable = (position[:-1].view(1, 1, -1) < position.view(1, -1, 1)) & same_doc[
            :, :, :-1
        ]  # [B, t, s]
        reach = readable.unsqueeze(1).to(weight.dtype)  # [B, 1, t, s]
        agreement = None
        if self.enclave is not None:
            votes = reach * graded.view(batch, 1, 1, length - 1)
            if self.ungraded or self.even_writes:
                weight = graded.unsqueeze(1) * self.enclave.mean_verdict.to(
                    weight.dtype
                )
                weight = weight.expand(batch, heads, length - 1)
        mass = weight.unsqueeze(2) * reach  # [B, H, t, s]
        if self.log_width is not None:
            flat, window = mass, self._window(position).to(weight.dtype)
            mass = flat * window
            if self.unwindowed:
                total = flat.sum(-1, keepdim=True).clamp_min(1e-12)
                mass = flat * mass.sum(-1, keepdim=True) / total
        if self.enclave is not None:
            if self.log_width is not None:
                votes = votes * window
            agreement = self.enclave.agreement(
                votes.expand(batch, heads, length, length - 1), correction
            )
        affinity = torch.einsum("bthd,bshd->bhts", queries, keys)
        if self.sharp and not self.blunt:
            mix = self._pick(affinity, mass)
        else:
            mix = affinity * mass / (1.0 + mass.sum(-1, keepdim=True))
        read = torch.einsum("bhts,bshd->bthd", mix, error).reshape(batch, length, dim)
        shift = self.output(read).to(hidden_states.dtype)

        if self.enclave is not None:
            shift = shift + self.enclave(
                grades, agreement, graded, valid, hidden_states, record
            )
            if self.effort is not None:
                self.effort.hear(self.enclave.signals)
        if self.cache is not None:
            shift = shift + self.cache(hidden_states, record)
            if self.effort is not None:
                shift = shift + self.effort(hidden_states, record)
            if record and self.enclave.updates > 0:
                # What a cached member is read by outlives its document: the line
                # before the document bent it.
                unbent = self.cache.regrade or self.cache.novelty
                surprise = self.enclave.surprise(grades, graded, unbent)
                self.cache.observe(
                    hidden_states[:, :-1],
                    correction,
                    grades.verdict,
                    surprise,
                    graded,
                    None if docs is None else docs[:, :-1],
                    answer=answer,
                    seen=seen,
                )
        if self.witness is not None:
            testimony = torch.cat([decision, gap.unsqueeze(-1)], dim=-1)
            shift = shift + self.witness(
                testimony, graded, readable, hidden_states, record
            )
        if record:
            straight = hit if grades is None else grades.straight
            self._record(weight, hit, straight, graded, seen, shift, hidden_states)
        return shift

    def _pick(self, affinity: Tensor, mass: Tensor) -> Tensor:
        """The share of each write in each read, ``[B, H, t, s]``; what is missing from
        one is the share of taking nothing."""
        scale = self.log_sharpness.exp().view(-1, 1, 1)
        scores = (scale * (affinity - self.bar.view(-1, 1, 1))).float()
        # A write that counts for nothing is closed, with no log of 0 for the gradient.
        scores = scores + mass.float().clamp_min(1e-12).log()
        scores = scores.masked_fill(mass <= 0, float("-inf"))
        nothing = torch.zeros_like(scores[..., :1])
        return torch.cat([scores, nothing], -1).softmax(-1)[..., :-1].to(mass.dtype)

    def _grade_by_gradient(
        self,
        hidden_states: Tensor,
        answer: Tensor,
        seen: Tensor,
        graded: Tensor,
        position: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """``hinge`` and ``tempered``: grades from a predictor the training loss
        reaches through the read. Returns the write weights ``[B, T-1, H]``, the
        hits, the cosine gaps and the corrections ``[B, T-1, D]``."""
        batch, length, _ = hidden_states.shape
        heads = self.heads
        guess = F.normalize(self.predict(hidden_states), dim=-1)  # p_s
        similarity = (guess @ answer.transpose(1, 2))[:, :-1]  # [B, s, j], s < T-1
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
        correction = answer[:, 1:] - guess[:, :-1]
        return weight, hit, true_next - best_seen, correction

    @torch.no_grad()
    def _record(
        self,
        weight: Tensor,
        hit: Tensor,
        straight: Tensor,
        graded: Tensor,
        seen: Tensor,
        shift: Tensor,
        hidden_states: Tensor,
    ) -> None:
        """One loop's readings as one flat tensor (read back once per forward):
        hit rate, chance, read size, support share, head load, then per head the
        mean write weight and the effective writers, then per quarter of the
        sequence the mean write weight, then the hit rate before bending."""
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
            by_quarter.append((weight.mean(1) * mask).sum() / mask.sum().clamp_min(1.0))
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
                            per_head.max()
                            * self.heads
                            / per_head.sum().clamp_min(1e-12),
                        ]
                    ),
                    mean_head,
                    writers_head,
                    torch.stack(by_quarter),
                    (straight.float().sum() / count).view(1),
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
                "quarters": row[5 + 2 * heads : -1],
                "straight": row[-1],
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
        if self.enclave is not None and self.enclave.bend:
            readings["hit_straight"] = exit_["straight"]
        if self.enclave is None:  # one verdict serves every head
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

    def probes(self) -> List[Tuple[str, Any, str]]:
        runs = super().probes()
        if self.routing == "hashed":
            runs.append(("unhashed", self, "unhashed"))
        if self.witness is not None:
            runs.append(("witness", self.witness, "shuffled"))
        if self.grade == "tempered":
            runs.append(("pooled", self, "pooled"))
        if self.enclave is not None:
            if not self.even_writes:
                runs.append(("ungraded", self, "ungraded"))
            runs.append(("enclave", self.enclave, "shuffled"))
            if self.enclave.bend:
                runs.append(("straight", self.enclave, "straight"))
        if self.log_width is not None:
            runs.append(("unwindowed", self, "unwindowed"))
        if self.sharp:
            runs.append(("blunt", self, "blunt"))
        if self.cache is not None:
            runs.append(("cache", self.cache, "off"))
            runs.append(("cache_shuffled", self.cache, "shuffled"))
            if self.cache.exchange:
                runs.append(("exchange", self.cache, "silent"))
            if self.cache.judge is not None:
                for flag in ("ghosted", "unjudged", "unedited"):
                    runs.append((flag, self.cache.judge, flag))
        return runs

    def get_metrics(self) -> Dict[str, float]:
        if not self._readings:
            return {}
        metrics = {
            f"fast_weights/{key}": value for key, value in self._readings.items()
        }
        if self.enclave is None:
            tau = self.log_scale.detach().float().exp().tolist()
            if self.grade == "tempered":
                for h, value in enumerate(tau):
                    metrics[f"fast_weights/temperature_h{h}"] = value
            else:
                metrics["fast_weights/scale"] = tau[0]
        if self.log_width is not None:
            for h, value in enumerate(self.log_width.detach().float().exp().tolist()):
                metrics[f"fast_weights/window_h{h}"] = value
        if self.sharp:
            for h, value in enumerate(self.bar.detach().float().tolist()):
                metrics[f"fast_weights/bar_h{h}"] = value
            sharpness = self.log_sharpness.detach().float().exp().tolist()
            for h, value in enumerate(sharpness):
                metrics[f"fast_weights/sharpness_h{h}"] = value
        for part in (self.witness, self.enclave, self.cache, self.effort):
            if part is not None:
                for key, value in part.get_metrics().items():
                    metrics[f"fast_weights/{key}"] = value
        return metrics
