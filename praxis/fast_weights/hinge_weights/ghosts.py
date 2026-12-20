"""Ghosts at the cache's door: what it answers has to beat itself in the wrong seats.

A position's exchange with the cache (praxis/fast_weights/hinge_weights/cache.py) ends in one answer.
It leaves the cache in five versions: as it is, as the model edits it, and as three
*ghosts*, the same numbers moved and sign-flipped by the quaternion units
(praxis/transforms/algebra.py). A ghost has the answer's size and content exactly, and
stands at a right angle to it, so it is the answer with nothing left but how much of it
there is. An answer that cannot be told from its ghosts says nothing in particular.

**The judge** is Siamese: one tower reads every version, and the state through a map of
its own, and the cosine between the two is the score. A hinge passes them on: the best has full say, one that
trails it by the margin has none. The shares add to one, so where the judge cannot tell,
versions at right angles are averaged and little gets through. A ghost that wins is
passed on too: to the map behind it, it is a second reading at no extra weights.

**What it learns from** is the cache alone. Every stored vector holds a state and the
correction the enclave went on to make there, which is the truth about that state:

1. The true correction has to beat its three ghosts, and three other vectors'
   corrections.
2. Of the five versions of what the other sets answered, the one nearest the truth has
   to win.

Each is a hinge whose margin is how much further from the truth the loser is, as a
difference of cosines, so versions that are equally wrong owe each other nothing. Both
sides of every pair are first turned by the same random unit. Each version of a
correction is then the right one as often as it is a decoy, so the judge cannot go by a
ghost's looks and has to read the state to know which seats are the right ones.

Two readings come of the first hinge. *Seats*: the truth beats its ghosts. What all
corrections have in common is enough for that. *State*: the truth beats corrections made
elsewhere, in the same seats. Only an answer that belongs to its state can.

The edit starts as no change. It is trained toward the truth on the same pairs, and by
the model's own loss through what is passed on. That loss does not reach the judge.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.transforms.algebra import structure_matrices, tables
from praxis.winding.figure_eight import hinge_share

WIDTH = 64
# The scale of a cosine, in margins.
SHARPNESS = 4.0
# The versions an answer leaves in; the rest are its ghosts.
PLAIN, EDITED, VERSIONS = 0, 1, 5
# Other vectors' corrections a true one is held against.
OTHERS = 3


def _unit_rms(x: Tensor) -> Tensor:
    return x / x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


def ghost_units() -> Tensor:
    """``[4, 4, 4]``: how the ghosts of the quaternion algebra lie to its first block.
    The identity and three quarter turns; a product of any two is a third, up to sign.
    """
    blocks = structure_matrices(*tables("quaternion")).float()
    return blocks[0].t() @ blocks


class GhostJudge(nn.Module):
    """Picks between an answer, the model's edit of it, and its ghosts.

    Args:
        dim: size of the states and the answers; a multiple of 4.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 4:
            raise ValueError(f"ghosts need a hidden size divisible by 4, got {dim}")
        self.dim = dim
        self.register_buffer("units", ghost_units(), persistent=False)
        self.tower = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, WIDTH, bias=False)
        )
        # A state is not a correction: this says what a state asks for.
        self.ask = nn.Linear(dim, dim, bias=False)
        nn.init.eye_(self.ask.weight)
        self.edit = nn.Linear(2 * dim, dim, bias=False)
        nn.init.zeros_(self.edit.weight)
        # Probes: ``ghosted`` passes on a ghost of what won; ``unjudged`` passes the
        # plain answer; ``unedited`` takes the edit out.
        self.ghosted = False
        self.unjudged = False
        self.unedited = False
        self._passed: Optional[Tensor] = None
        self._taught: Optional[Tuple[Tensor, Optional[Tensor]]] = None

    def extra_repr(self) -> str:
        return f"dim={self.dim}, versions={VERSIONS}"

    def turned(self, x: Tensor, units: Tensor) -> Tensor:
        """``x`` ``[..., D]`` with every four neighbors turned by ``units``
        ``[..., 4, 4]``."""
        fours = x.unflatten(-1, (-1, 4))
        return (fours @ units.to(x.dtype).transpose(-2, -1)).flatten(-2)

    def edited(self, state: Tensor, answer: Tensor) -> Tensor:
        if self.unedited:
            return answer
        return _unit_rms(answer + self.edit(torch.cat([answer, state], -1)))

    def versions(self, state: Tensor, answer: Tensor) -> Tensor:
        """``[..., 5, D]``: the answer, the edit, the three ghosts."""
        ghosts = [self.turned(answer, unit) for unit in self.units[1:]]
        return torch.stack([answer, self.edited(state, answer), *ghosts], -2)

    def score(self, state: Tensor, versions: Tensor) -> Tensor:
        """``[..., V]``: how well each version fits the state, in margins."""
        asks = F.normalize(self.tower(self.ask(state)).float(), dim=-1)
        offers = F.normalize(self.tower(versions).float(), dim=-1)
        return SHARPNESS * (offers @ asks.unsqueeze(-1)).squeeze(-1)

    def forward(self, state: Tensor, answer: Tensor, record: bool) -> Tensor:
        """What gets through of ``answer`` ``[B, T, D]``."""
        versions = self.versions(state, answer)
        with torch.no_grad():
            scores = self.score(state, versions)
            share = hinge_share(scores)
            share = (share / share.sum(-1, keepdim=True)).to(answer.dtype)
        passed = (share.unsqueeze(-1) * versions).sum(-2)
        if self.unjudged:
            passed = answer
        if self.ghosted:
            passed = self.turned(passed, self.units[1])
        if record:
            with torch.no_grad():
                wins = F.one_hot(scores.argmax(-1), VERSIONS).float().mean((0, 1))
                size = passed.float().square().mean(-1).sqrt().mean()
                moved = versions[..., EDITED, :] - answer
                moved = moved.float().square().mean(-1).sqrt().mean()
                self._passed = torch.cat([wins, torch.stack([size, moved])])
        return passed

    def lesson(
        self, state: Tensor, truth: Tensor, answer: Tensor, fresh: Tensor
    ) -> Tensor:
        """The loss on stored vectors ``[M, D]``: their states, the corrections that
        were made there, and what the other sets answered. ``fresh`` marks members
        that no lesson has used."""
        count = len(state)
        kind = torch.randint(4, (count,), device=state.device)
        sign = torch.randint(2, (count, 1, 1), device=state.device) * 2.0 - 1.0
        view = sign * self.units[kind]
        # A ghost's own sign is random as well, or the sign would give it away.
        flips = torch.randint(2, (3, count, 1), device=state.device) * 2.0 - 1.0
        decoys = [
            flip.to(truth.dtype) * self.turned(truth, unit)
            for flip, unit in zip(flips, self.units[1:])
        ]
        # The next member, which is often from the same document, and two further off.
        others = [truth.roll(1 + far * count // 4, 0) for far in range(OTHERS)]
        pairs = torch.stack([truth, *decoys, *others], 1)
        versions = self.versions(state, answer)
        heard, edited = versions.detach(), versions[:, EDITED]
        seen, sides = self.turned(state, view), view.unsqueeze(1)
        losses, results = [], []
        for offers in (pairs, heard):
            scores = self.score(seen, self.turned(offers, sides))
            near = F.cosine_similarity(offers.float(), truth.float().unsqueeze(1), -1)
            best = near.argmax(-1, keepdim=True)
            owed = near.gather(1, best) - near
            losses.append(F.relu(owed + scores - scores.gather(1, best)).mean())
            results.append((scores.detach(), near))
        missed = 1.0 - F.cosine_similarity(edited.float(), truth.float(), -1)
        with torch.no_grad():
            scores, near = results[0]
            # A copy of the truth is no decoy.
            beats = (scores[:, :1] > scores[:, 1:]) | (near[:, 1:] > 0.999)
            right = torch.stack([beats[:, :3].all(-1), beats[:, 3:].all(-1)]).float()
            scores, near = results[1]
            picked = near.gather(1, scores.argmax(-1, keepdim=True)).squeeze(1)
            told = [
                *right.mean(1),
                near[:, PLAIN].mean(),
                near[:, EDITED].mean(),
                near[:, 2:].mean(),
                picked.mean(),
            ]
            new = right[:, fresh].mean(1) if bool(fresh.any()) else None
            self._taught = (torch.stack(told), new)
        return sum(losses) + missed.mean()

    def readings(self) -> Dict[str, Tensor]:
        """This forward's readings; forgets them."""
        out: Dict[str, Tensor] = {}
        if self._passed is not None:
            wins, size, moved = self._passed[:VERSIONS], *self._passed[VERSIONS:]
            out["ghosts_win_plain"] = wins[PLAIN]
            out["ghosts_win_edited"] = wins[EDITED]
            out["ghosts_win_ghost"] = wins[2:].sum()
            out["ghosts_passed_size"] = size
            out["ghosts_edit_size"] = moved
        if self._taught is not None:
            told, new = self._taught
            names = ("seats", "state")
            names += ("truth_plain", "truth_edited", "truth_ghost", "truth_picked")
            out.update({f"ghosts_{name}": value for name, value in zip(names, told)})
            if new is not None:
                out["ghosts_seats_new"], out["ghosts_state_new"] = new
        self._passed = self._taught = None
        return out
