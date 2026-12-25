"""An enclave: a grader the main loss can read and cannot reach.

A predictor trained only through what its corrections do to the answer has no
reason to predict well, and one that always misses makes every position write.
Here the predictor is state. It is the ridge regression from a position's state
to the next position's input, solved in closed form from running averages taken
in the forward pass::

    C_hh <- average of (h_s - mean h)(h_s - mean h)^T
    C_hy <- average of (h_s - mean h)(y_s - mean y)^T
    P     = (C_hh + lambda I)^-1 C_hy

``y_s`` is the normalized next input together with the position's own verdict, so
the same solve also yields a forecast of the verdict. There is no loss to weigh
against cross-entropy and no learning rate. ``lambda`` is a fixed fraction of the
mean eigenvalue of ``C_hh``.

The verdict ``v_s`` is a rank: the share of the inputs position ``s`` has seen
that match its prediction better than the true next input does. 0 = the truth
beat them all; 0.5 = chance. Before the first update there is no predictor, every
verdict is 0 and nothing is written.

The line bends inside a document (``bend``). Wherever the fixed predictor is
beaten, the position becomes a support vector: a stored example that pulls later
predictions toward the truth it missed and away from the inputs that beat it::

    guess_t <- guess_t + sum_{s < t} a_s (z_s . z_t) (truth_s - rivals_s)

``z`` is the state whitened by ``C_hh``, ``rivals_s`` the mean of the seen inputs
that beat ``truth_s``, and ``a_s`` a step of ``BEND`` of the guess's own length, or 0
where the truth won. This is one round of the passive-aggressive rule for a
multi-class SVM, and it is a causal K/V read whose weights are the multipliers.
The examples never move; the multipliers bend the line. Both halves are needed:
toward the truth alone makes guesses resemble the past and lose to it.

What crosses back to the model, besides the corrections the verdicts weigh:

* the forecast at position ``t``: how badly this position is expected to miss,
  available before its answer arrives;
* the surprise at ``t - 1``: verdict minus forecast, available once ``x_t`` is in;
* the agreement among the corrections in each head's window at ``t``: the mean
  cosine between two different ones. 0 = unrelated, 1 = all the same, whatever
  their number. A property of the set: no single correction has it. Every
  correction has one vote. Weighing votes by the verdicts discarded most of what
  agreement says about the coming loss.

The forecast and the surprise are measured in running standard deviations of the
verdict, each head's agreement in its own, so heads whose windows hold few
corrections and many arrive on one scale. All are clipped, detached, and arrive
through one learned map that starts at zero. The states graded here still come
from the model, so the model can shape what is graded. It cannot stop the grading
by breaking the grader.

The statistics are updated once per trained forward, after the solve, from its
exit loop, so the predictor is one fixed function inside a solve and every grade
in training is on text the predictor was not fitted on. The averages are plain
means until the window of ``DECAY`` fills. An update that is not finite is
dropped. Under data parallel training every rank uses rank 0's statistics: the
wrapper broadcasts buffers at each forward.
"""

from typing import Dict, NamedTuple, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.fast_weights.base import DECAY

# The ridge, as a fraction of the mean eigenvalue of the state covariance.
RIDGE = 0.01
# Standard deviations at which a signal is clipped.
CLIP = 3.0
# How far one support vector moves the guess it got wrong, relative to its length.
BEND = 0.1


def _spread(mean: Tensor, square: Tensor) -> Tensor:
    """Standard deviation from a running mean and mean square."""
    return (square - mean.square()).clamp_min(0).sqrt().clamp_min(1e-3)


class Grades(NamedTuple):
    """The enclave's reading of one loop, all detached."""

    verdict: Tensor  # [B, T-1], share of seen inputs that beat the true next one
    hit: Tensor  # [B, T-1], bool: none did
    straight: Tensor  # [B, T-1], bool: none did before the line was bent
    gap: Tensor  # [B, T-1], cosine of the true next input minus the best seen
    correction: Tensor  # [B, T-1, D], the next input minus its prediction
    forecast: Tensor  # [B, T], the verdict expected at each position
    unbent: Tensor  # [B, T-1], the verdict before the document bent the line


class Lesson(NamedTuple):
    """What the trained solve's exit loop leaves to be learned from, all detached."""

    state: Tensor  # [B, T-1, D], where the prediction was made
    answer: Tensor  # [B, T-1, D], the true next input, unit length
    correction: Tensor  # [B, T-1, D], that minus the prediction
    verdict: Tensor  # [B, T-1]
    forecast: Tensor  # [B, T-1], the verdict expected
    graded: Tensor  # [B, T-1], bool: which of them have a next input


class Enclave(nn.Module):
    """A next-input predictor held as running statistics, and what it lets out.

    Args:
        dim: hidden size of the states and the inputs.
        heads: heads whose agreement crosses back.
        bend: whether each document's misses bend the predictor for the rest of it.
    """

    def __init__(self, dim: int, heads: int, bend: bool = False) -> None:
        super().__init__()
        self.dim, self.heads, self.bend = dim, heads, bend
        self.register_buffer("updates", torch.zeros(1))
        self.register_buffer("mean_state", torch.zeros(dim))
        self.register_buffer("mean_answer", torch.zeros(dim + 1))
        self.register_buffer("state_state", torch.zeros(dim, dim))
        self.register_buffer("state_answer", torch.zeros(dim, dim + 1))
        self.register_buffer("verdict_square", torch.zeros(1))
        self.register_buffer("agreement_mean", torch.zeros(heads))
        self.register_buffer("agreement_square", torch.zeros(heads))
        self.register_buffer("weight", torch.zeros(dim, dim + 1))
        if bend:
            self.register_buffer("precision", torch.zeros(dim, dim))
        # W with W C_hh W^T = I: the inverse of the covariance's Cholesky factor.
        self.register_buffer("whitener", torch.zeros(dim, dim))
        self.read = nn.Linear(2 + heads, dim, bias=False)
        nn.init.zeros_(self.read.weight)
        # Probes: ``shuffled`` gives each row another row's signals; ``straight``
        # holds the line where the running statistics put it.
        self.shuffled = False
        self.straight = False
        # What the last loop said of every position, ``[B, T, 2 + heads]``: the grade
        # expected, how the position before it surprised, and the heads' agreement.
        self.signals: Optional[Tensor] = None
        self.lesson: Optional[Lesson] = None
        self._read: Optional[Tuple[Tensor, Tensor, Tensor]] = None
        self._readings: Dict[str, float] = {}

    def extra_repr(self) -> str:
        return f"dim={self.dim}, decay={DECAY}, ridge={RIDGE}, bend={self.bend}"

    @property
    def mean_verdict(self) -> Tensor:
        return self.mean_answer[-1]

    @property
    def verdict_spread(self) -> Tensor:
        """The verdict's running standard deviation."""
        return _spread(self.mean_verdict.float(), self.verdict_square.float())

    @torch.no_grad()
    def whiten(self, state: Tensor) -> Tensor:
        """``state`` as unit vectors in which every direction the states vary in
        counts alike. Zeros before the first update."""
        with torch.autocast(state.device.type, enabled=False):
            offset = state.detach().float() - self.mean_state.float()
            return F.normalize(offset @ self.whitener.float().t(), dim=-1)

    @torch.no_grad()
    def grade(
        self,
        hidden_states: Tensor,
        answer: Tensor,
        seen: Tensor,
        graded: Tensor,
        record: bool,
    ) -> Grades:
        """Grade every position against the true next input and every seen one.

        ``answer`` [B, T, D] holds the unit inputs, ``seen`` [B, T-1, T] which of
        them each position has read, ``graded`` [B, T-1] which have a next one."""
        with torch.autocast(hidden_states.device.type, enabled=False):
            state, answer = hidden_states.detach().float(), answer.detach().float()
            mean_input = self.mean_answer[:-1].float()
            predicted = (state - self.mean_state.float()) @ self.weight.float()
            guess, forecast = predicted[:, :-1, :-1], predicted[..., -1]
            forecast = (forecast + self.mean_verdict.float()).clamp(0.0, 1.0)
            centered = answer - mean_input
            unit = F.normalize(centered, dim=-1)
            fitted = self.updates > 0
            similarity, truth, rivals = self._compare(guess, unit, seen)
            straight = graded & ~rivals.any(-1) & fitted
            unbent = rivals.sum(-1).float() / seen.sum(-1).clamp_min(1).float()
            unbent = unbent * graded.float()
            if self.bend and not self.straight:
                offset = state[:, :-1] - self.mean_state.float()
                guess = guess + self._bend(guess, offset, unit, rivals, seen, graded)
                similarity, truth, rivals = self._compare(guess, unit, seen)
            graded_f = graded.float()
            beaten = rivals.sum(-1).float()
            verdict = beaten / seen.sum(-1).clamp_min(1).float() * graded_f
            best = similarity.masked_fill(~seen, float("-inf")).amax(-1)
            gap = torch.where(graded, truth - best, torch.zeros_like(truth))
            hit = graded & (verdict == 0) & fitted
            correction = centered[:, 1:] - guess
            if record:
                self.lesson = Lesson(
                    state[:, :-1],
                    answer[:, 1:],
                    correction,
                    verdict,
                    forecast[:, :-1],
                    graded,
                )
            return Grades(verdict, hit, straight, gap, correction, forecast, unbent)

    @staticmethod
    def _compare(
        guess: Tensor, unit: Tensor, seen: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Cosines ``[B, s, j]`` of each guess with every input, that of the true
        next one ``[B, s]``, and which seen inputs beat it ``[B, s, j]``."""
        similarity = F.normalize(guess, dim=-1) @ unit.transpose(1, 2)
        truth = torch.diagonal(similarity, offset=1, dim1=1, dim2=2)
        return similarity, truth, (similarity > truth.unsqueeze(-1)) & seen

    def _bend(
        self,
        guess: Tensor,
        offset: Tensor,
        unit: Tensor,
        rivals: Tensor,
        seen: Tensor,
        graded: Tensor,
    ) -> Tensor:
        """What the document's earlier misses add to each guess, ``[B, T-1, D]``."""
        rivals = rivals.float()
        count = rivals.sum(-1, keepdim=True)
        value = unit[:, 1:] - (rivals @ unit) / count.clamp_min(1.0)
        keys = offset @ self.precision.float()
        size = (keys * offset).sum(-1).clamp_min(1e-9)
        miss = graded.float() * (count.squeeze(-1) > 0).float()
        multiplier = BEND * miss * guess.norm(dim=-1) / size  # [B, s]
        # Position t may use the miss at s once it has read s's answer.
        reach = seen[:, :, 1:].float()  # [B, t, s]
        weight = (offset @ keys.transpose(1, 2)) * reach * multiplier.unsqueeze(1)
        return weight @ value

    @staticmethod
    @torch.no_grad()
    def agreement(mass: Tensor, correction: Tensor) -> Tensor:
        """``[B, H, T, S]`` weights over ``[B, S, D]`` corrections to the
        weighted mean cosine between two different ones, ``[B, T, H]``."""
        mass = mass.detach().float()
        unit = F.normalize(correction.detach().float(), dim=-1)
        total = torch.einsum("bhts,bsd->bhtd", mass, unit).pow(2).sum(-1)
        alone = mass.pow(2).sum(-1)
        whole = mass.sum(-1).pow(2)
        pairs = whole - alone
        # One correction, or none, agrees with nothing.
        several = pairs > 1e-3 * whole
        cosine = (total - alone) / torch.where(several, pairs, torch.ones_like(pairs))
        return (cosine * several).clamp(-1.0, 1.0).transpose(1, 2)

    @torch.no_grad()
    def regrade(self, state: Tensor, truth: Tensor, rivals: Tensor) -> Tensor:
        """How much stored positions surprise the predictor as it is now, in standard
        deviations of the verdict, ``[N]``. ``state`` [N, D] is where each prediction
        was made, ``truth`` [N, D] the unit input that came next, ``rivals`` [N, R, D]
        a sample of the unit inputs it had seen. The verdict is read on the sample and
        on the straight line: the document that bent it is gone."""
        with torch.autocast(state.device.type, enabled=False):
            predicted = (state.float() - self.mean_state.float()) @ self.weight.float()
            guess = F.normalize(predicted[:, :-1], dim=-1)
            forecast = (predicted[:, -1] + self.mean_verdict.float()).clamp(0.0, 1.0)
            mean_input = self.mean_answer[:-1].float()
            truth = F.normalize(truth.float() - mean_input, dim=-1)
            rivals = F.normalize(rivals.float() - mean_input, dim=-1)
            against = (guess * truth).sum(-1, keepdim=True)
            beaten = torch.einsum("nd,nrd->nr", guess, rivals) > against
            verdict = beaten.float().mean(-1)
            return (verdict - forecast) / self.verdict_spread

    def surprise(self, grades: Grades, graded: Tensor, unbent: bool = False) -> Tensor:
        """Verdict minus forecast in standard deviations of the verdict, ``[B, T-1]``.
        ``unbent`` reads the verdict of the line before the document bent it, which is
        what outlives the document."""
        spread = _spread(self.mean_verdict.float(), self.verdict_square.float())
        verdict = grades.unbent if unbent else grades.verdict
        return (verdict - grades.forecast[:, :-1]) * graded.float() / spread

    def forward(
        self,
        grades: Grades,
        agreement: Tensor,
        graded: Tensor,
        valid: Tensor,
        hidden_states: Tensor,
        record: bool,
    ) -> Tensor:
        """What crosses back, for every position: ``[B, T, D]``."""
        mean, square = self.mean_verdict.float(), self.verdict_square.float()
        spread = _spread(mean, square)
        signals = torch.cat(
            [
                ((grades.forecast - mean) / spread).unsqueeze(-1),
                # Position t learns how t - 1 went.
                F.pad(self.surprise(grades, graded), (1, 0)).unsqueeze(-1),
                (agreement - self.agreement_mean.float())
                / _spread(self.agreement_mean.float(), self.agreement_square.float()),
            ],
            dim=-1,
        ).clamp(-CLIP, CLIP)
        # 0 is every signal's neutral value: padding, and no statistics yet.
        signals = signals * valid.unsqueeze(-1).float() * (self.updates > 0).float()
        if self.shuffled:
            # One row alone has no donor and gets the neutral value.
            signals = (
                signals.roll(1, dims=0)
                if signals.shape[0] > 1
                else torch.zeros_like(signals)
            )
        self.signals = signals.detach()
        out = self.read(signals.detach().to(self.read.weight.dtype))
        if record:
            with torch.no_grad():
                size = (
                    out.detach().float().norm()
                    / hidden_states.detach().float().norm().clamp_min(1e-12)
                )
                held = agreement * valid.unsqueeze(-1)
                count = valid.sum().clamp_min(1)
                self._read = (
                    size,
                    held.sum((0, 1)) / count,
                    held.square().sum((0, 1)) / count,
                )
        return out.to(hidden_states.dtype)

    def release(self) -> None:
        """Update the statistics from the trained solve's exit loop, and read it out."""
        if self.lesson is not None:
            size, agreement, square = self._read
            readings = self._update(self.lesson, agreement, square)
            readings["enclave_read_size"] = float(size)
            for h, value in enumerate(agreement.tolist()):
                readings[f"agreement_h{h}"] = value
            self._readings = readings
        self.lesson = self._read = self.signals = None

    @torch.no_grad()
    def _update(
        self, lesson: Lesson, agreement: Tensor, agreement_square: Tensor
    ) -> Dict[str, float]:
        keep = lesson.graded
        targets = torch.cat([lesson.answer, lesson.verdict.unsqueeze(-1)], dim=-1)
        state, targets, forecast = (
            x[keep] for x in (lesson.state, targets, lesson.forecast)
        )
        count = state.shape[0]
        if count == 0:
            return {}
        readings = {}
        verdict = targets[:, -1]
        fitted = bool(self.updates > 0)
        if fitted and count > 1:
            a, b = forecast - forecast.mean(), verdict - verdict.mean()
            scale = (a.norm() * b.norm()).clamp_min(1e-12)
            readings["forecast_correlation"] = float((a * b).sum() / scale)
        with torch.autocast(state.device.type, enabled=False):
            rate = max(1 - DECAY, 1.0 / (float(self.updates) + 1.0))
            fresh = {
                "mean_state": state.mean(0),
                "mean_answer": targets.mean(0),
                "state_state": state.t() @ state / count,
                "state_answer": state.t() @ targets / count,
                "verdict_square": verdict.square().mean().view(1),
                "agreement_mean": agreement,
                "agreement_square": agreement_square,
            }
            moved = {
                name: getattr(self, name).float().lerp(value, rate)
                for name, value in fresh.items()
            }
            mean = moved["mean_state"]
            covariance = moved["state_state"] - torch.outer(mean, mean)
            cross = moved["state_answer"] - torch.outer(mean, moved["mean_answer"])
            ridge = RIDGE * covariance.diagonal().mean().clamp_min(1e-12)
            covariance.diagonal().add_(ridge)
            factor, failed = torch.linalg.cholesky_ex(covariance)
            weight = torch.cholesky_solve(cross, factor)
            whitener = torch.linalg.solve_triangular(
                factor, torch.eye(self.dim, device=factor.device), upper=False
            )
            usable = failed == 0
            for value in (weight, whitener, *moved.values()):
                usable = usable & value.isfinite().all()
            readings["enclave_dropped"] = 0.0 if bool(usable) else 1.0
            if not bool(usable):
                return readings
            change = (weight - self.weight.float()).norm() / weight.norm().clamp_min(
                1e-12
            )
            for name, value in moved.items():
                getattr(self, name).copy_(value)
            if self.bend:
                self.precision.copy_(torch.cholesky_inverse(factor))
            self.weight.copy_(weight)
            self.whitener.copy_(whitener)
            self.updates.add_(1)
            readings["enclave_movement"] = float(change)
        return readings

    def get_metrics(self) -> Dict[str, float]:
        return dict(self._readings)
