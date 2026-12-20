"""Fast weights that gather every correction into groups of similar positions.

At every position an enclave (praxis/fast_weights/enclave.py) predicts the next input
from the state. What it got wrong is the correction. Here the corrections of all text
seen so far are kept as averages over groups of positions whose states resemble each
other (praxis/fast_weights/cluster_weights/groups.py). The store never grows, and every
position adds to it. A group's average is worth more the more positions it rests on, so
hits are kept as well as misses.

**Read.** At every loop of the solve a position finds the groups near its state and is
told three things, through maps that start at zero:

* the correction usually made there;
* how much worse than expected such positions are predicted, in standard deviations of
  the verdict;
* how many positions that rests on, against the average group.

The groups are fixed inside a forward and the read is soft, so the solve keeps its fixed
point. No gradient reaches a group or the state through this read: the model can learn
what the groups mean and cannot bend the states to reach them.

**Streaming and refits.** After each trained forward its positions join their nearest
groups. One pass over a stream leaves groups in poor places, so now and then s-means
(praxis/fast_weights/cluster_weights/smeans.py) makes them afresh from the last
``64 * groups`` positions. The new groups have to earn it: for ``TRIAL`` forwards both
sets learn and both predict the corrections of text neither has seen, and the better one
stays. Refits come at each doubling of the positions held, then once per turnover.

**The comparison.** The groups are worth having only if they know more than something
simpler of the same size. So on text none of them has seen, each of these predicts the
corrections too (``explained_*``, the share of their variance):

* ``average``: one average of all corrections, the same for every position. It is what
  the enclave gets wrong everywhere, as when it trails a model that moves fast;
* ``stored``: as many single positions as there are groups, drawn from the recent ones;
* ``recent``: all of the recent positions, 64 times the storage;
* ``network``: a network with as many hidden units as there are groups, trained by
  gradient on the same corrections, which nothing reads;
* ``document``: the document's own earlier corrections, picked by a softmax, and the
  same with each weighed by its verdict or summed as ``hinge`` does.

Each gets one scale, fitted on earlier forwards. Readings average over recent ones.

Beside a kind that has an enclave (``meet``) this one uses it. Alone, it has its own,
whose forecast and surprise the model reads as well.
"""

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.fast_weights.base import DECAY, FastWeights
from praxis.fast_weights.cluster_weights.groups import (
    Groups,
    Members,
    Recent,
    recall_each,
)
from praxis.fast_weights.cluster_weights.smeans import nearest, smeans
from praxis.fast_weights.enclave import CLIP, Enclave

# Recent positions kept for a refit, and the fewest that make a first one, per group.
ROOM = 64
FEWEST = 4
# Forwards a refit is tried for, and forwards between two full comparisons.
TRIAL = 8
COMPARE_EVERY = 8
# Running-average decay of the comparisons: each reading covers the last ten or so.
STEADY = 0.9
MEMORIES = (
    "groups",
    "average",
    "stored",
    "recent",
    "network",
    "document",
    "document_by_verdict",
    "document_summed",
)


class ClusterWeights(FastWeights):
    """Corrections averaged over groups of similar positions, across all text.

    Args:
        config: model config; reads ``hidden_size``.
        groups: how many groups there are.
    """

    def __init__(self, config: Any, groups: int = 2048) -> None:
        super().__init__()
        dim = config.hidden_size
        self.dim = dim
        self.groups = Groups(dim, groups)
        self.challenger = Groups(dim, groups, saved=False)
        # Per memory: its prediction times the truth, and times itself.
        self.register_buffer("fit", torch.zeros(len(MEMORIES), 2))
        self.output = nn.Linear(dim, dim, bias=False)
        self.signal = nn.Linear(2, dim, bias=False)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.signal.weight)
        self.network = nn.Sequential(
            nn.Linear(dim, groups), nn.GELU(), nn.Linear(groups, dim)
        )
        self.own: Optional[Enclave] = None
        self._lent: List[Enclave] = []  # in a list, so it is not registered twice
        self._met = False
        # Probe: every position is told what another group says.
        self.shuffled = False
        self._recent = Recent(dim, ROOM * groups)
        self._since, self._fitted_on = 0, 0
        self._trial: List[Tuple[Tensor, Tensor, Tensor]] = []
        self._trying = False
        self._won: List[float] = []
        self._forwards = 0
        self._tally: Dict[str, Tuple[float, float]] = {}
        self._centers: Optional[Tensor] = None
        self._members: Optional[Members] = None
        self._guess: Optional[Tensor] = None
        self._size: Optional[Tensor] = None
        self._readings: Dict[str, float] = {}

    def extra_repr(self) -> str:
        return f"dim={self.dim}, groups={self.groups.count}"

    @property
    def enclave(self) -> Enclave:
        return self._lent[0] if self._lent else self.own

    def meet(self, others: Sequence[FastWeights]) -> None:
        self._met = bool(others)
        found = [getattr(other, "enclave", None) for other in others]
        self._lent = [enclave for enclave in found if enclave is not None][:1]

    def furnish(
        self, layers: Iterable[nn.Module], beside: Iterable[nn.Module] = ()
    ) -> None:
        if not self._lent:
            self.own = Enclave(self.dim, heads=0)

    def begin(
        self,
        inputs: Tensor,
        valid: Optional[Tensor] = None,
        block_ids: Optional[Tensor] = None,
    ) -> None:
        super().begin(inputs, valid, block_ids)
        known = self.groups.formed and bool(self.enclave.updates > 0)
        self._centers = self.groups.places(self.enclave) if known else None

    # --- the solve ---------------------------------------------------------------

    def read(self, hidden_states: Tensor) -> Optional[Tensor]:
        batch, length, dim = hidden_states.shape
        if length < 2:
            return None
        record = self.training and torch.is_grad_enabled()
        added = None if self.own is None else self._grade(hidden_states, record)
        if self._centers is None:
            return added
        with torch.no_grad(), torch.autocast(hidden_states.device.type, enabled=False):
            place = self.enclave.whiten(hidden_states).flatten(0, 1)
            told = self.groups.recall(place, self._centers, int(self.shuffled))
            crowd = self.groups.size.log1p()
            signals = torch.stack(
                [
                    told.surprise / self.enclave.verdict_spread,
                    (told.crowd - crowd.mean()) / crowd.std().clamp_min(1e-3),
                ],
                -1,
            ).clamp(-CLIP, CLIP)
            correction = math.sqrt(dim) * told.correction
            if self._valid is not None:
                real = self._valid.reshape(-1, 1).to(correction.dtype)
                correction, signals = correction * real, signals * real
        dtype = self.output.weight.dtype
        out = self.output(correction.to(dtype)) + self.signal(signals.to(dtype))
        out = out.view(batch, length, dim).to(hidden_states.dtype)
        if record:
            with torch.no_grad():
                size = hidden_states.detach().float().norm().clamp_min(1e-12)
                self._size = out.detach().float().norm() / size
        return out if added is None else added + out

    def _grade(self, hidden_states: Tensor, record: bool) -> Tensor:
        """Grade every position with the module's own enclave; what it lets out."""
        _, valid, _, seen, graded = self.sight(hidden_states)
        answer = F.normalize(self._input.to(self.output.weight.dtype), dim=-1)
        grades = self.own.grade(hidden_states, answer, seen, graded, record)
        none = hidden_states.new_zeros(*hidden_states.shape[:2], 0).float()
        return self.own(grades, none, graded, valid, hidden_states, record)

    # --- after the solve ---------------------------------------------------------

    def loss(self) -> Optional[Tensor]:
        """The network's own loss. It reaches the network alone, and its value is 0."""
        members = self._gather()
        if members is None:
            return None
        place = math.sqrt(self.dim) * members.place
        guess = self.network(place.to(self.output.weight.dtype)).float()
        self._guess = guess.detach()
        loss = (guess - members.correction).square().sum(-1).mean()
        return loss - loss.detach()

    @torch.no_grad()
    def _gather(self) -> Optional[Members]:
        """The exit loop's positions that have a next input, or None before the enclave
        can predict anything."""
        lesson = self.enclave.lesson
        if self._members is None and lesson is not None and self.enclave.updates > 0:
            keep = lesson.graded
            state = lesson.state[keep]
            surprise = (lesson.verdict - lesson.forecast)[keep]
            correction = lesson.correction[keep]
            members = Members(self.enclave.whiten(state), state, correction, surprise)
            if len(state) and all(bool(x.isfinite().all()) for x in members):
                self._members = members
        return self._members

    def release(self) -> None:
        """Compare, learn the forward's corrections, and refit when it is time."""
        members = self._gather()
        if members is not None:
            with torch.no_grad(), torch.autocast(
                members.state.device.type, enabled=False
            ):
                self._learn(members)
        if self.own is not None:
            self.own.release()
        self._centers = self._members = self._guess = self._size = None
        super().release()

    def _learn(self, members: Members) -> None:
        if self._centers is not None:
            if self._trying:
                self._try(members)
            if self._forwards % COMPARE_EVERY == 0:
                self._readings.update(self._compare(members))
            self.groups.join(members, self._centers)
            self._forwards += 1
        self._recent.add(members)
        self._since += len(members.surprise)
        held = self._recent.held
        if (
            not self._trying
            and held >= FEWEST * self.groups.count
            and self._since >= self._fitted_on
        ):
            self._refit()
            self._since, self._fitted_on = 0, held

    def _refit(self) -> None:
        """Make the groups afresh. The first ones are used at once; later ones go on
        trial."""
        recent = self._recent.take(self.enclave)
        centers = smeans(recent.place, self.groups.count, seed=self._forwards)
        if self.groups.formed:
            self._trying, self._trial = True, []
            self.challenger.join(recent, centers, fade=0.0)
        else:
            self.groups.join(recent, centers, fade=0.0)

    def _try(self, members: Members) -> None:
        """Both sets predict, then the new one learns. After ``TRIAL`` forwards the
        better one stays."""
        centers = self.challenger.places(self.enclave)
        truth, scale = members.correction, self._scale("groups")
        errors = [
            (truth - scale * groups.recall(members.place, at).correction).square().sum()
            for groups, at in ((self.groups, self._centers), (self.challenger, centers))
        ]
        self._trial.append((*errors, truth.square().sum()))
        self.challenger.join(members, centers)
        if len(self._trial) < TRIAL:
            return
        old, new, total = torch.tensor(self._trial).sum(0).tolist()
        if new < old:
            self.groups.become(self.challenger)
            self._centers = self.groups.places(self.enclave)
        self._won = [*self._won, float(new < old)][-16:]
        self._readings["explained_before_refit"] = 1 - old / max(total, 1e-12)
        self._readings["explained_after_refit"] = 1 - new / max(total, 1e-12)
        self._readings["refits_kept"] = sum(self._won) / len(self._won)
        self._trying, self._trial = False, []

    # --- the comparison ----------------------------------------------------------

    def _scale(self, name: str) -> float:
        """The least-squares scale of one memory's predictions, from earlier forwards."""
        cross, square = self.fit[MEMORIES.index(name)].tolist()
        return max(cross, 0.0) / square if square > 0 else 0.0

    def _explained(self, name: str, guess: Tensor, truth: Tensor) -> float:
        scale, row = self._scale(name), self.fit[MEMORIES.index(name)]
        fresh = torch.stack([(guess * truth).sum(), guess.square().sum()])
        row.mul_(DECAY).add_(fresh)
        left = (truth - scale * guess).square().sum()
        return self._share(f"explained_{name}", left, truth.square().sum())

    def _share(self, name: str, left: Tensor, whole: Tensor) -> float:
        """One minus what is ``left`` of the ``whole``, over the recent comparisons."""
        before = self._tally.get(name, (0.0, 0.0))
        now = [STEADY * a + float(b) for a, b in zip(before, (left, whole))]
        self._tally[name] = (now[0], now[1])
        return 1 - now[0] / max(now[1], 1e-12)

    def _compare(self, members: Members) -> Dict[str, float]:
        """What each memory says of the corrections of text it has not seen."""
        truth, groups = members.correction, self.groups
        sharpness = 2.0 * math.sqrt(self.dim)
        told = groups.recall(members.place, self._centers)
        scale = self._scale("groups")
        average = groups.size @ groups.correction / groups.size.sum()
        guesses = {"groups": told.correction, "average": average.expand_as(truth)}
        if self._recent.held >= groups.count:
            for name, count in (("stored", groups.count), ("recent", None)):
                store = self._recent.take(self.enclave, count)
                guesses[name] = recall_each(members.place, store, sharpness)
        if self._guess is not None:
            guesses["network"] = self._guess
        guesses.update(self._inside())
        readings = {
            f"explained_{name}": self._explained(name, guess, truth)
            for name, guess in guesses.items()
        }
        # Do groups that rest on more positions know more?
        size = groups.size[nearest(members.place, self._centers)[0]]
        left = (truth - scale * told.correction).square().sum(-1)
        whole = truth.square().sum(-1)
        order = size.argsort()
        half = len(order) // 2
        for name, rows in (("small", order[:half]), ("large", order[half:])):
            name = f"explained_by_{name}"
            readings[name] = self._share(name, left[rows].sum(), whole[rows].sum())
        # The enclave's own share of the input, and the miss forecast with and without
        # the groups' record.
        lesson = self.enclave.lesson
        answer = lesson.answer[lesson.graded] - self.enclave.mean_answer[:-1].float()
        name = "explained_enclave"
        readings[name] = self._share(name, whole.sum(), answer.square().sum())
        verdict = lesson.verdict[lesson.graded]
        spread = (verdict - verdict.mean()).square().sum()
        for name, miss in (
            ("state", members.surprise),
            ("groups", members.surprise - told.surprise),
        ):
            name = f"forecast_{name}"
            readings[name] = self._share(name, miss.square().sum(), spread)
        count = max(1, groups.count // 100)
        readings["in_use"] = float((groups.size >= 1).float().mean())
        readings["largest"] = float(
            groups.size.topk(count).values.sum() / groups.size.sum()
        )
        readings["typical_size"] = float(groups.size.median())
        if self._size is not None:
            readings["read_size"] = float(self._size)
        return readings

    def _inside(self) -> Dict[str, Tensor]:
        """What each document's own earlier corrections say, by three rules."""
        lesson = self.enclave.lesson
        place = self.enclave.whiten(lesson.state)
        near = place @ place.transpose(1, 2)
        length = near.shape[-1]
        past = torch.ones(length, length, dtype=torch.bool, device=near.device).tril(-1)
        past = past & lesson.graded.unsqueeze(1)
        if self._block_ids is not None:
            docs = self._block_ids[:, :-1]
            past = past & (docs.unsqueeze(2) == docs.unsqueeze(1))
        verdict = lesson.verdict.unsqueeze(1)
        # The sharpness and the bar a head of ``sharp`` hinge weights starts at.
        scores = math.sqrt(self.dim) * (near - 0.5)
        nothing = torch.zeros_like(scores[..., :1])

        def picked(scores: Tensor, open_: Tensor) -> Tensor:
            scores = scores.masked_fill(~open_, float("-inf"))
            return torch.cat([scores, nothing], -1).softmax(-1)[..., :-1]

        weighed = verdict * past
        shares = {
            "document": picked(scores, past),
            "document_by_verdict": picked(
                scores + verdict.clamp_min(1e-12).log(), past & (verdict > 0)
            ),
            "document_summed": near * weighed / (1 + weighed.sum(-1, keepdim=True)),
        }
        return {
            name: (share @ lesson.correction)[lesson.graded]
            for name, share in shares.items()
        }

    def probes(self) -> List[Tuple[str, Any, str]]:
        runs = super().probes()
        if self._met:
            runs.append(("clusters", self, "off"))
        return [*runs, ("clusters_shuffled", self, "shuffled")]

    def get_metrics(self) -> Dict[str, float]:
        metrics = {f"cluster_weights/{k}": v for k, v in self._readings.items()}
        if self.own is not None:
            for key, value in self.own.get_metrics().items():
                metrics[f"fast_weights/{key}"] = value
        return metrics
