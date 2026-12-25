"""A deep equilibrium loop: the recurrent block solved to its fixed point.

Bai, Kolter & Koltun, "Deep Equilibrium Models" (arXiv:1909.01377): the answer is
the fixed point ``z* = f(z*, x)``, not wherever the iteration started. Here ``f``
is one trip through the ``--num-layers`` blocks, reading the decoder input at
every step through ``kl_log_reinject``'s adapter, and the state starts from that
profile's noise. Without the re-read a fixed point cannot depend on ``x``, and
iterating to one collapses (next/ouroboros.md measured 4096 inputs landing on 8
points).

Every forward, training included, iterates until the whole state's relative
residual ``||z_k - z_{k-1}|| / ||z_k||`` drops below the loop's tolerance, or
the ``depth // num_layers`` budget runs out. There is no sampled loop count: the
solve decides. The tolerance is ``TOLERANCE`` at every loop, or, given a finer
``finest`` (``equilibrium_sloped``), eases in log space from ``TOLERANCE`` at the
first refinement to ``finest`` at the last loop, one level per loop, so a solve
that keeps going is held to a finer standard the longer it runs. With
``patience`` above 1 (``equilibrium_sloped`` uses 2), the residual must stay
under the tolerance for that many loops in a row before the solve stops: a
loop that dips under and then rises again (a relapse) does not end it.

A fixed point needs one ``f``, so blocks see every loop at the first loop's depth
indices (``block_depth``): per-depth activation banks, Curse-of-Depth scaling and
widths would otherwise make each loop a different function. ``folds_depth`` in
``praxis/halting/__init__.py`` sizes the activation bank to match.

The gradient is Jacobian-free (Fung et al., arXiv:2103.12803): the state is
detached at the start of every loop, so the backward pass runs through the last
loop only, from a state at (or near) the fixed point, and drops the
``(I - J)^-1`` factor of the exact implicit gradient. The re-read input keeps its
graph in that last loop, so the encoder still trains. Memory does not grow with
the number of loops. Each loop still records a graph that the next loop's detach
frees.

Readings, per mode (``train``/``eval``): loops used (the Halting Distribution),
how often the solve met the tolerance before the budget, the residual at the
first refinement and at exit, the contraction rate between them (near 0 would
mean ``f`` ignores its own state, a feedforward net in a loop), and the share
of positions whose own residual is under 1e-1 to 1e-4 at exit: the "is
anything left unsettled" test of next/switching_equilibria.md.

Four readings test the paper's hum-and-chirp picture (research/, "information
density"), which the solve makes measurable:

  * Relapses, under ``patience`` above 1: the share of solves in which a loop
    under its tolerance was followed by one over it, and how many times that
    happened at each loop. Near 0 = the first dip was always real settling;
    relapses piling up at particular loops = something arrives there that
    moves the state again.
  * Settling by position: the exit residual per quarter of the sequence, head to
    tip. The paper predicts a still head and a live tip, but a causal solve has
    its own reason to settle head-first (position t inherits the error of every
    position before it), so this shape alone does not support the claim.
  * Steepening: ``log10`` of the tip quarter's move over the head quarter's,
    at the first refinement and at exit, relative to each position's norm and
    in absolute units. The paper's falsifier, read on a loop that settles: the
    tip should stay live while the head settles, so the tilt should rise
    across the solve. The run's first steps are the untrained null. Causal
    error propagation also raises it, and no control for that is built.
  * Token-to-token change: ``||z*_t - z*_{t-1}|| / ||z*_t||`` at exit, overall
    and per quarter, against the same ratio on the loop's input and between
    random pairs of tokens. Below the input's = the solve makes neighbors more
    alike than it found them; below the random pairs' = closeness is about
    adjacency, not one shared direction every token carries.
  * Warm start, training only, every ``PROBE_EVERY``-th recorded solve: re-solve
    without gradient from the fixed point shifted one position (token t starts
    at token t-1's answer) and count the loops each position takes to settle,
    against the cold solve from noise and against a start at a random other
    token's answer. Warm beating random is what makes it about neighbors rather
    than about starting anywhere on the solution set. Few warm loops = consecutive answers sit
    close in the function's own terms; only positions that settled in both
    solves are compared. The warm solve's own length sits beside the cold one's.
    The gap between the warm and cold end states is whether the fixed point is
    unique (a contraction's is).
  * Solved tighter, on the same probe forwards: the cold solve continued, with
    whatever it carries between loops, until its residual is a tenth of
    the tolerance it stopped at. The gap to where it stopped is how much the answer still
    depends on stopping at the tolerance. A model that reads its own loop
    history (``--kv-mixing loop_history``) would show it here if it leaned on
    the size of the last moves rather than their direction.
"""

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from praxis.halting.reinject import ReinjectedKLHalting

# Relative residual of the whole state at which the solve stops, at the first
# refinement (and at every loop, unless a finer last tolerance is given). Fixed,
# not swept: the per-position shares below read the same solve at four
# tolerances, so the choice is visible rather than hidden.
TOLERANCE: float = 1e-2
# The last loop's tolerance under ``equilibrium_sloped``.
FINEST: float = 1e-4
# Per-position residuals read at exit, as powers of ten.
SETTLED_EXPONENTS = (1, 2, 3, 4)
# Smoothing of the per-pass readings, so a logging step shows a trend rather
# than whichever pass happened to come last.
READING_DECAY: float = 0.9
# Quarters of the sequence the position readings split into, head to tip.
POSITION_BUCKETS = ("head", "q2", "q3", "tip")
# Recorded training solves between warm-start probes. Each probe is one more solve
# without gradient, so this keeps its cost near a tenth of a solve per step.
PROBE_EVERY: int = 16
# Smoothing of the probe readings. Probes are PROBE_EVERY times rarer than
# passes, so at READING_DECAY their trend would lag by hundreds of steps.
PROBE_DECAY: float = 0.5
# The tighter solve's tolerance, as a fraction of the one the solve stopped at.
TIGHTER: float = 0.1


def _ratio(step: Tensor, scale: Tensor, weight: Tensor) -> Tensor:
    """``||step|| / ||scale||`` over the positions ``weight`` keeps, as a scalar."""
    num = (weight * step.square()).sum()
    den = (weight * scale.square()).sum()
    return num.sqrt() / den.sqrt().clamp_min(1e-12)


def _time_parts(states: Tensor, weight: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Per pair of neighbors: ``||s_t - s_{t-1}||``, ``||s_t||`` and whether both are real."""
    states = states.float()
    step = (states[:, 1:] - states[:, :-1]).norm(dim=-1)
    return step, states[:, 1:].norm(dim=-1), weight[:, 1:] * weight[:, :-1]


def _by_bucket(step: Tensor, scale: Tensor, weight: Tensor) -> Dict[str, float]:
    """``_ratio`` within each quarter of every sequence's real positions, head to tip."""
    rank = weight.cumsum(dim=1) - 1
    length = weight.sum(dim=1, keepdim=True).clamp_min(1)
    index = (rank * len(POSITION_BUCKETS) / length).floor()
    readings = {}
    for i, label in enumerate(POSITION_BUCKETS):
        part = weight * (index == i)
        if bool(part.any()):
            readings[label] = float(_ratio(step, scale, part))
    return readings


def _tilt(step: Tensor, scale: Tensor, weight: Tensor) -> Optional[float]:
    """``log10`` of the tip quarter's move over the head quarter's, or None."""
    buckets = _by_bucket(step, scale, weight)
    head, tip = buckets.get(POSITION_BUCKETS[0]), buckets.get(POSITION_BUCKETS[-1])
    if head is None or tip is None:
        return None
    return math.log10(max(tip, 1e-12) / max(head, 1e-12))


def _random_partner(weight: Tensor) -> Tensor:
    """For each position, another real position of the same sequence, ``[B, T]``.

    The control for the neighbor readings: whatever holds for token t-1 and not
    for a random token of the same sequence is about adjacency.
    """
    real = weight > 0
    order = torch.argsort((~real).to(torch.int8), dim=1, stable=True)
    length = real.sum(dim=1, keepdim=True)
    rank = (real.cumsum(dim=1) - 1).clamp_min(0)
    others = (length - 1).clamp_min(1)
    pick = (torch.rand(weight.shape, device=weight.device) * others).long()
    pick = torch.minimum(pick, others - 1)
    pick = pick + (pick >= rank).long()  # skip the position itself
    return order.gather(1, pick.clamp(max=weight.size(1) - 1))


def _gather(states: Tensor, index: Tensor) -> Tensor:
    return states.gather(1, index.unsqueeze(-1).expand(-1, -1, states.size(-1)))


class EquilibriumHalting(ReinjectedKLHalting):
    """Solve the re-reading loop to its fixed point; gradient through the last loop."""

    FOLDS_DEPTH = True

    def __init__(
        self,
        config: Any,
        finest: float = TOLERANCE,
        patience: int = 1,
        **kwargs: Any,
    ) -> None:
        super().__init__(config, **kwargs)
        if not 0.0 < finest <= TOLERANCE:
            raise ValueError(f"finest must be in (0, {TOLERANCE}], got {finest}")
        if patience < 1:
            raise ValueError(f"patience must be at least 1, got {patience}")
        self.finest = finest
        self.patience = patience
        if self.max_loops < 2:
            raise ValueError(
                "--halting-type equilibrium iterates the --num-layers blocks to a "
                f"fixed point, so --depth must be at least twice --num-layers (got "
                f"depth {self.depth}, num_layers {self.num_layers})."
            )
        self._prev: Optional[Tensor] = None
        self._first_residual: Optional[float] = None
        self._refinements = 0
        # Tip-over-head tilt of the first refinement, relative and absolute.
        self._first_tilt: Dict[str, Optional[float]] = {}
        # Per position, the first loop whose move fell under that loop's
        # tolerance; 0 = not yet.
        self._settled_at: Optional[Tensor] = None
        self._solved = False
        # Loops in a row whose residual was under their tolerance.
        self._streak = 0
        # Loops of this solve at which the residual rose back over its tolerance.
        self._relapsed_at: List[int] = []
        # Per mode, relapses counted by the loop they happened at.
        self._relapses: Dict[str, Dict[int, int]] = {"train": {}, "eval": {}}
        self._stopped_at = 0  # the loop the last recorded solve stopped at
        # Training solves whose readings were recorded. Under an effort profile
        # only full solves record, so the probe counts these, not forwards.
        self._recorded = 0
        self._valid: Optional[Tensor] = None  # [B, T] real positions, this forward
        self._readings: Dict[str, Dict[str, float]] = {"train": {}, "eval": {}}

    def extra_repr(self) -> str:
        text = f"max_loops={self.max_loops}, tolerance={TOLERANCE}"
        if self.finest < TOLERANCE:
            text += f", finest={self.finest}"
        if self.patience > 1:
            text += f", patience={self.patience}"
        return text

    def tolerance(self, loop: int) -> float:
        """The residual under which loop ``loop`` (from 1) stops the solve.

        ``TOLERANCE`` at the first refinement (loop 2), eased geometrically to
        ``finest`` at the last loop.
        """
        span = self.max_loops - 2
        if span <= 0 or self.finest >= TOLERANCE:
            return TOLERANCE
        share = min(max(loop - 2, 0) / span, 1.0)
        return TOLERANCE * (self.finest / TOLERANCE) ** share

    def get_depth(self) -> int:
        self._prev = None
        self._first_residual = None
        self._refinements = 0
        self._first_tilt = {}
        self._settled_at = None
        self._solved = False
        self._streak = 0
        self._relapsed_at = []
        return self.depth

    def mask(self, valid: Optional[Tensor]) -> None:
        self._valid = valid

    def _weight(self, like: Tensor) -> Tensor:
        """``[B, T]`` 1.0 at real positions, 0.0 at padding, for a ``[B, T, ...]`` tensor."""
        valid = self._valid
        if valid is None or valid.shape != like.shape[:2]:
            return torch.ones(like.shape[:2], device=like.device)
        return valid.to(device=like.device, dtype=torch.float32)

    def release(self) -> None:
        super().release()
        self._valid = None

    def block_depth(self, current_depth: int) -> int:
        # f must be one function: every loop presents the first loop's depths,
        # so per-depth activations, depth scaling and widths repeat.
        return current_depth % self.num_layers

    def inject(self, hidden_states: Tensor, current_depth: int) -> Tensor:
        if current_depth % self.num_layers == 0:
            hidden_states = hidden_states.detach()
        return super().inject(hidden_states, current_depth)

    @torch.no_grad()
    def check(self, hidden_states: Tensor, current_depth: int) -> bool:
        if not self._is_loop_boundary(current_depth):
            return False
        loop_r = (current_depth + 1) // self.num_layers
        last = current_depth >= self.depth - 1
        current = hidden_states.detach().float()
        previous, self._prev = self._prev, current
        if previous is None:
            # Loop 1 is the move out of noise; there is no refinement to read.
            return False

        # Padded positions are left out: a short sequence's tail must not decide
        # when the real positions have settled.
        weight = self._weight(current)
        step = (current - previous).norm(dim=-1)
        scale = current.norm(dim=-1)
        residual = float(_ratio(step, scale, weight))
        per_position = step / scale.clamp_min(1e-12)
        tolerance = self.tolerance(loop_r)
        if self._settled_at is None:
            self._settled_at = torch.zeros_like(per_position, dtype=torch.long)
        self._settled_at.masked_fill_(
            (self._settled_at == 0) & (per_position < tolerance), loop_r
        )
        if self._first_residual is None:
            self._first_residual = residual
            if self.record_metrics:
                self._first_tilt = self._tilts(step, scale, weight)
        self._refinements += 1
        converged = residual < tolerance
        if self._streak and not converged:
            self._relapsed_at.append(loop_r)
        self._streak = self._streak + 1 if converged else 0
        if not (self._streak >= self.patience or last):
            return False

        if self.record_metrics:
            self._record(loop_r, converged, residual, step, scale, current, weight)
        return True

    def _record(
        self,
        loops: int,
        converged: bool,
        residual: float,
        step: Tensor,
        scale: Tensor,
        states: Tensor,
        weight: Tensor,
    ) -> None:
        self._solved = True
        self._stopped_at = loops
        if self.training:
            self._recorded += 1
        mode = "train" if self.training else "eval"
        hist = self._train_hist if self.training else self._eval_hist
        hist[loops] = hist.get(loops, 0) + 1
        relapses = self._relapses[mode]
        for loop in self._relapsed_at:
            relapses[loop] = relapses.get(loop, 0) + 1
        values = {
            "loops": float(loops),
            "converged": 1.0 if converged else 0.0,
            "residual": residual,
            "tolerance": self.tolerance(loops),
            "first_residual": float(self._first_residual),
        }
        if self.patience > 1:
            # Only a solve that waits for a second loop can see its first dip undone.
            values["relapse"] = 1.0 if self._relapsed_at else 0.0
        if self._refinements >= 2 and self._first_residual > 0:
            # Geometric mean shrink per loop, first refinement to exit: f's
            # contraction rate. Near 0 = f barely reads its own state (a
            # feedforward net in a loop); near 1 = it barely contracts.
            values["contraction"] = (residual / self._first_residual) ** (
                1.0 / (self._refinements - 1)
            )
        per_position = step / scale.clamp_min(1e-12)
        real = weight.sum().clamp_min(1)
        for e in SETTLED_EXPONENTS:
            settled = (per_position < 10.0**-e).float() * weight
            values[f"settled_e{e}"] = float(settled.sum() / real)
        for label, value in _by_bucket(step, scale, weight).items():
            values[f"residual_{label}"] = value
        # The deviation profile's steepening across the solve: tip over head at
        # the first refinement and at exit. Relative reads each position's move
        # against its own norm; absolute keeps the per-position scale.
        for kind, value in self._tilts(step, scale, weight).items():
            if value is not None:
                values[f"{kind}_exit"] = value
        for kind, value in self._first_tilt.items():
            if value is not None:
                values[f"{kind}_first"] = value
        if states.size(1) >= 2:
            pairs = _time_parts(states, weight)
            if bool(pairs[2].any()):
                values["time_residual"] = float(_ratio(*pairs))
                for label, value in _by_bucket(*pairs).items():
                    values[f"time_residual_{label}"] = value
                partner = _gather(states.float(), _random_partner(weight))
                values["pair_residual"] = float(
                    _ratio(
                        (states.float() - partner).norm(dim=-1),
                        states.float().norm(dim=-1),
                        weight,
                    )
                )
                if self._input is not None and self._input.shape == states.shape:
                    values["input_time_residual"] = float(
                        _ratio(*_time_parts(self._input.detach(), weight))
                    )
        self._fold(mode, values)

    @staticmethod
    def _tilts(
        step: Tensor, scale: Tensor, weight: Tensor
    ) -> Dict[str, Optional[float]]:
        return {
            "tilt": _tilt(step, scale, weight),
            "abs_tilt": _tilt(step, torch.ones_like(step), weight),
        }

    def _fold(
        self, mode: str, values: Dict[str, float], decay: float = READING_DECAY
    ) -> None:
        readings = self._readings[mode]
        for key, value in values.items():
            old = readings.get(key)
            readings[key] = (
                value if old is None else decay * old + (1.0 - decay) * value
            )

    def wants_probe(self) -> bool:
        return (
            self.training
            and self.record_metrics
            and self._solved
            and self._settled_at is not None
            and self._settled_at.size(1) >= 2
            and self._recorded % PROBE_EVERY == 1
        )

    def _solve_from(
        self,
        start: Tensor,
        step: Callable[[Tensor], Tensor],
        weight: Tensor,
        tolerance: Optional[float] = None,
    ) -> Tuple[int, Tensor, Tensor]:
        """Loops run, per-position first settled loop (0 = never) and end state.

        Stops under ``tolerance``, or under the solve's own tolerance with the
        start counted as the first loop, so the first step is a refinement.
        """
        state, previous = start, start.float()
        settled_at = torch.zeros(start.shape[:2], dtype=torch.long, device=start.device)
        loops, streak = 0, 0
        for loops in range(1, self.max_loops + 1):
            bound = self.tolerance(loops + 1) if tolerance is None else tolerance
            state = step(state)
            current = state.float()
            move = (current - previous).norm(dim=-1)
            scale = current.norm(dim=-1)
            previous = current
            settled_at.masked_fill_(
                (settled_at == 0) & (move / scale.clamp_min(1e-12) < bound), loops
            )
            streak = streak + 1 if float(_ratio(move, scale, weight)) < bound else 0
            if streak >= self.patience:
                break
        return loops, settled_at, previous

    @torch.no_grad()
    def probe(
        self,
        hidden_states: Tensor,
        step: Callable[[Tensor], Tensor],
        restart: Optional[Callable[[], None]] = None,
    ) -> None:
        """Re-solve from other tokens' fixed points, and read the solves.

        ``step`` runs one loop of the blocks without gradient. Tighter: the cold
        solve continued to a tenth of the tolerance, before anything restarts.
        Warm: token t starts at token t-1's cold answer. Random: at the answer of
        a random other token of the same sequence. Token 0 has nothing before it
        and is left out of the comparison. ``restart`` runs before each solve
        that starts over.
        """
        cold = hidden_states.detach()
        weight = self._weight(cold)
        compared = weight.clone()
        compared[:, 0] = 0.0
        cold_at = self._settled_at
        cold_float = cold.float()
        tight_loops, _, tight_end = self._solve_from(
            cold, step, weight, tolerance=self.tolerance(self._stopped_at) * TIGHTER
        )
        tight_gap = _ratio(
            (tight_end - cold_float).norm(dim=-1), cold_float.norm(dim=-1), weight
        )
        shifted = torch.cat([cold[:, :1], cold[:, :-1]], dim=1)
        if restart is not None:
            restart()
        warm_loops, warm_at, warm_end = self._solve_from(shifted, step, weight)
        random_start = _gather(cold, _random_partner(weight))
        if restart is not None:
            restart()
        random_loops, random_at, _ = self._solve_from(random_start, step, weight)
        gap = _ratio(
            (warm_end - cold_float).norm(dim=-1), cold_float.norm(dim=-1), compared
        )
        # Loops per position compare only positions that settled in every solve:
        # one still moving when its solve stopped has no count to compare.
        both = compared * ((cold_at > 0) & (warm_at > 0) & (random_at > 0))
        count = both.sum().clamp_min(1)
        self._fold(
            "train",
            {
                "warm_loops": float(warm_loops),
                "random_loops": float(random_loops),
                "warm_position_loops": float((warm_at * both).sum() / count),
                "random_position_loops": float((random_at * both).sum() / count),
                "cold_position_loops": float((cold_at * both).sum() / count),
                "start_gap": float(gap),
                "tight_loops": float(tight_loops),
                "tight_gap": float(tight_gap),
            },
            decay=PROBE_DECAY,
        )

    def get_metrics(self) -> Dict[str, Any]:
        metrics: Dict[str, Any] = {
            "halting/max_loops": self.max_loops,
            "halting/finest_tolerance": self.tolerance(self.max_loops),
            "halting/patience": self.patience,
        }
        for mode, readings in self._readings.items():
            for key, value in readings.items():
                metrics[f"halting/{mode}_{key}"] = value
        for mode, hist in (("train", self._train_hist), ("eval", self._eval_hist)):
            if any(hist.values()):
                for r, count in hist.items():
                    metrics[f"halting/{mode}_r_{r}"] = count
        if self.patience > 1:
            for mode, counts in self._relapses.items():
                for r, count in counts.items():
                    metrics[f"halting/{mode}_relapse_r_{r}"] = count
        return metrics
