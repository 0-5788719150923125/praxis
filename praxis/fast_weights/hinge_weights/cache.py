"""A small cache of support vectors that outlive their document.

The corrections in praxis/fast_weights/hinge_weights/hinge.py are gone when their document ends.
Here the hardest of them stay. After each trained forward one document is drawn,
and the positions it surprised the enclave at (verdict above forecast by more than
``SURPRISE`` standard deviations) are stored together as one set. Each member holds
the enclave's values at that position: the state the prediction was made from, the
correction, the verdict and the surprise. A set is as long as its document was
surprising, up to ``LENGTH``. Everything stored is detached: no gradient reaches it.

**Meaning.** A stored vector belongs to an older version of the model, so nothing
guarantees that it still says anything. Each member therefore keeps its text: the
``SPAN`` tokens that end with the input the enclave missed. One learned map turns a
member, together with the mean of its set, into a vector the model can read, and
that same vector has to spell the member's text. The text is the artifact, since it
made the set, and the witness, since it grades what the model takes the set to mean.
This loss trains the map and the speller alone. It cannot reach the enclave or the
trunk, so it has no weight to tune against cross-entropy, and it is left out of the
reported loss: it arrives as a gradient with a value of zero.

**Read.** At every loop of the solve each position scores the sets, a set's score
being the log of the mean over its members, so length alone earns nothing::

    w_{t,k} = softmax_k(log mean_i exp(q_t . k_{k,i}))        and one empty set at 0
    block input <- block input + O sum_k w_{t,k} sum_i a_{t,k,i} m_{k,i}

A position that wants none of them puts its weight on the empty set. ``O`` starts at
zero. Every set comes from an earlier forward, so a read cannot see ahead.

**Price.** A set is kept for what it does. In the backward pass the derivative of the
loss in ``w_{t,k}`` says what a little more of set ``k`` would change, so::

    price_k = - sum_t w_{t,k} dL/dw_{t,k}

is, to first order, the loss the model would gain by losing the set: the multiplier
of a support vector, read as a shadow price. A running average of it decides which
set leaves when another enters. A newcomer enters at the mean price, so it stays
long enough to be priced itself. Among equal prices the oldest leaves. Text that is
hard because it is noise enters like any other and is priced out.

**Regrade** (``regrade``). The price is estimated from the loss and is mostly noise
at this size. Surprise can be measured: each member also keeps its state as it was,
the input that came next and ``RIVALS`` of the inputs it had seen, so the enclave as
it is now can grade it again (``Enclave.regrade``). The set whose members surprise it
least on average leaves; a set the model has learned is no longer a support vector.
A regrade has no document to bend the line, so such a cache also admits by the
surprise of the line before the document bent it: what outlives the document.
Text that is hard because it is noise stays surprising only until the enclave's
forecast expects the miss, since surprise is the verdict above that forecast. The
price is still kept, so the two rules can be read against each other.

**Novelty** (``novelty``). A member is a support vector only if the rest of the cache
cannot stand in for it. Fit each member's correction from all the others by ridge
regression; its leverage is the share of that fit which comes from the member itself::

    h_i = c_i^T (C^T C + lambda I)^-1 c_i

1 = nothing else in the cache can say it, 0 = the others say it all. Every member under
``NOVEL`` leaves, the least novel first, since each one that leaves makes the others more
their own. The corrections were stored once and are compared only with each other, so
the rule needs no current model and is blind to age. A newcomer enters with the members
that pass, if at least ``FEWEST`` do; a set that falls under ``FEWEST`` leaves. When no
slot is free the set with the least mean novelty leaves, if the newcomer's is higher;
otherwise the newcomer is refused. The size of the cache follows from the geometry:
leverages sum to at most the hidden size, so at most twice that many members can stay.

**Absorption** (``absorb``). Novelty cannot tell when a member's lesson has moved into
the weights: its stored correction stays as unlike the others as it was. So every
``ABSORB_EVERY`` training steps the model reads each member's text again, and the
member leaves when the tokens it missed stand out from the rest of its window no more
than they do in ordinary text (praxis/fast_weights/hinge_weights/absorption.py). Those that leave are counted
as promoted.

**Exchange** (``exchange``). Without it a position's state asks the cache one question.
With it the two sides converse. Both apply one shared function from a vector to a
vector, at the same moments, each adding what only it can see::

    inner <- f(outer) + what the sets hold near outer
    outer <- f(inner) + the state that opened

Updating both at once runs two separate conversations, interleaved: one the backbone
opened, one the cache opened (with the mean of its sets). A hop that changes nothing
means the two agree, so the size of the last move is exactly how much it still matters
who spoke first. A position stops when that falls under ``TOLERANCE``, or after
``HOPS``. The first hop looks at the nearest sets and every later hop looks wider: the
``n``-th divides the sharpness by ``n``. The settled ``outer`` asks the question, and the
settled ``inner`` is added to the answer.

The same function is trained on the cache alone (``rehearse``). Every member opens with
its state and must hear its correction, then opens with its correction and must hear
its state, with its own set closed: the other sets have to hold enough to answer for it
in both directions. The distance between the two conversations is part of the same
loss, so the function learns to settle soon and to settle alike whoever opens. This
loss, like the spelling, stops at the cache's own maps.

**Ghosts** (``ghosts``). What the exchange answers is passed on only as far as it can be
told from itself in the wrong seats (praxis/fast_weights/hinge_weights/ghosts.py).

The cache is filled in training and only read outside it. Under data parallel
training every rank uses rank 0's sets: the wrapper broadcasts buffers at each forward.
"""

import math
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from praxis.fast_weights.base import DECAY
from praxis.fast_weights.enclave import RIDGE
from praxis.fast_weights.hinge_weights.ghosts import GhostJudge

# Most members a set can hold, and the fewest that make one.
LENGTH = 32
FEWEST = 2
# Tokens of text each member keeps, ending with the input that was missed.
SPAN = 16
# Standard deviations of the verdict above its forecast at which a position enters.
# A verdict is a share, so it cannot rise much further than this above its mean.
SURPRISE = 1.5
# Most hops of an exchange, and the relative move at which a position is settled.
HOPS = 8
TOLERANCE = 0.01
# Admissions between two counts of the patterns held.
COUNT_EVERY = 32
# Ejected sets the dashboard remembers.
REMEMBERED = 24
# Seen inputs a member keeps to be regraded against.
RIVALS = 16
# Leverage under which a member leaves: more of its fit comes from the others than
# from itself.
NOVEL = 0.5


def _unit_rms(x: Tensor) -> Tensor:
    return x / x.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


def effective_count(x: Tensor) -> Tensor:
    """How many distinct directions the rows of ``x`` hold: the exponential of the
    entropy of their Gram matrix's spectrum (the Vendi score). ``n`` copies of one
    vector count 1; ``n`` orthogonal vectors count ``n``."""
    with torch.autocast(x.device.type, enabled=False):
        x = F.normalize(x.float(), dim=-1)
        gram = x.t() @ x if x.shape[0] > x.shape[1] else x @ x.t()
        share = torch.linalg.eigvalsh(gram / max(x.shape[0], 1)).clamp_min(0)
    share = share / share.sum().clamp_min(1e-12)
    return torch.special.entr(share).sum().exp()


def _rank_agreement(a: Tensor, b: Tensor) -> float:
    """Spearman's rank correlation of two vectors."""
    ranks = [x.float().argsort().argsort().float() for x in (a, b)]
    ranks = [x - x.mean() for x in ranks]
    scale = (ranks[0].norm() * ranks[1].norm()).clamp_min(1e-12)
    return float((ranks[0] * ranks[1].to(ranks[0])).sum() / scale)


def irreplaceable(vectors: Tensor) -> Tuple[Tensor, Tensor]:
    """Which rows of ``vectors`` [N, D] stay when every row whose ridge leverage is
    under ``NOVEL`` leaves, the lowest first, and each row's leverage among those that
    stay. Each removal updates the inverse by one rank (Sherman-Morrison)."""
    x = vectors.detach().double().cpu()
    keep = torch.ones(len(x), dtype=torch.bool)
    if not len(x):
        return keep, x.new_zeros(0)
    gram = x.t() @ x
    ridge = RIDGE * gram.diagonal().mean().clamp_min(1e-12)
    inverse = torch.linalg.inv(gram + ridge * torch.eye(x.shape[1], dtype=x.dtype))
    leverage = ((x @ inverse) * x).sum(-1)
    while True:
        lowest = leverage.masked_fill(~keep, float("inf"))
        i = int(lowest.argmin())
        if float(lowest[i]) >= NOVEL:
            break
        keep[i] = False
        u = inverse @ x[i]
        rest = 1.0 - leverage[i]
        inverse += torch.outer(u, u) / rest
        leverage = leverage + (x @ u).square() / rest
    return keep, leverage.float()


class SupportCache(nn.Module):
    """Sets of support vectors kept across documents, with the text that made them.

    Args:
        dim: hidden size of the states and the corrections.
        vocab: number of token ids the text is written in.
        sets: how many sets the cache holds.
        exchange: whether a position converses with the cache before it reads.
        byte_offset: the id of byte 0, for naming kinds of text; None = not bytes.
        ghosts: whether the exchange's answer has to beat its own ghosts.
        regrade: whether the set that surprises the enclave least now leaves, in
            place of the cheapest.
        novelty: whether every member the rest of the cache can stand in for leaves.
    """

    metric_descriptions = {
        "support_constellation": {
            "description": (
                "The cache as a world seen from inside: land is what is stored, height "
                "is price, color is the kind of text. Craters are ejected sets."
            ),
            "snapshot": {
                "title": "The Enclave's World",
                "renderer": "inner_world",
                "group": "fast_weights",
                "order": 300,
            },
        },
    }

    def __init__(
        self,
        dim: int,
        vocab: int,
        sets: int,
        exchange: bool = False,
        byte_offset: Optional[int] = None,
        ghosts: bool = False,
        regrade: bool = False,
        novelty: bool = False,
        absorb: bool = False,
    ) -> None:
        super().__init__()
        if absorb and not novelty:
            raise ValueError("absorb drops members the way novelty does")
        if ghosts and not exchange:
            raise ValueError("ghosts are made of what the exchange answers")
        if regrade and novelty:
            raise ValueError("regrade and novelty are two rules for who leaves")
        self.dim, self.vocab, self.sets = dim, vocab, sets
        self.exchange, self.byte_offset = exchange, byte_offset
        # A member's values: state, correction, verdict, surprise.
        self.register_buffer("values", torch.zeros(sets, LENGTH, 2 * dim + 2))
        self.register_buffer("text", torch.full((sets, LENGTH, SPAN), -1))
        self.register_buffer("length", torch.zeros(sets, dtype=torch.long))
        self.register_buffer("price", torch.zeros(sets))
        # The admission each set came in on; 0 = empty.
        self.register_buffer("born", torch.zeros(sets, dtype=torch.long))
        self.register_buffer("admitted", torch.zeros(1, dtype=torch.long))
        self.regrade = regrade
        if regrade:
            # A member as the enclave graded it: the state, the next input and a
            # sample of the inputs it had seen, the last two unit length.
            self.register_buffer("graded_from", torch.zeros(sets, LENGTH, dim))
            self.register_buffer("truth", torch.zeros(sets, LENGTH, dim))
            self.register_buffer("rivals", torch.zeros(sets, LENGTH, RIVALS, dim))
        self.novelty = novelty
        if novelty:
            # Members that left a set that stayed.
            self.register_buffer("dropped", torch.zeros(sets, LENGTH, dtype=torch.bool))
        self.absorb = absorb
        if absorb:
            # Tokens at the end of each member's text that it missed, and how many
            # members have left because the model stopped missing them.
            self.register_buffer("missed", torch.zeros(sets, LENGTH, dtype=torch.long))
            self.register_buffer("promoted", torch.zeros(1, dtype=torch.long))
        # Set by the owner: the enclave that regrades, in a list so it is not a child.
        self.grader: List[nn.Module] = []
        self.member = nn.Linear(2 * dim + 2, dim, bias=False)
        self.context = nn.Linear(dim, dim, bias=False)
        self.meaning = nn.Linear(dim, dim)
        self.place = nn.Parameter(torch.randn(SPAN, dim))
        self.spell = nn.Linear(dim, vocab)
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.output.weight)
        if exchange:
            # f, and the map both sides look through to compare a vector with a set.
            self.turn = nn.Sequential(
                nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim, bias=False)
            )
            self.look = nn.Linear(dim, dim, bias=False)
        self.judge = GhostJudge(dim) if ghosts else None
        # The last admission a lesson has used, in this process.
        self._taught_up_to: Optional[int] = None
        # Probes: ``off`` drops the read; ``shuffled`` returns another set's members
        # for the one a position chose; ``silent`` reads without the exchange.
        self.off = False
        self.shuffled = False
        self.silent = False
        # What left, newest last: (admission, price, age, length, values).
        self._ejected: deque = deque(maxlen=REMEMBERED)
        # Regraded: each leaving set's surprise and its price's rank, each newcomer's
        # surprise, and the held sets' mean surprise and its rank agreement with price.
        self._left: deque = deque(maxlen=REMEMBERED)
        self._arrived: deque = deque(maxlen=REMEMBERED)
        self._judged: Optional[Tuple[float, float]] = None
        # Novelty: members dropped at each admission, whether each candidate was
        # refused, and the rank correlation of the members' novelty with their age.
        self._pruned: deque = deque(maxlen=REMEMBERED)
        self._refused: deque = deque(maxlen=REMEMBERED)
        self._novelty_age: Optional[float] = None
        # Absorption: at the last check, the share of members judged, the share of
        # those that left, and the median held lift over the ordinary one, in bits.
        self._absorbed: Optional[Tuple[float, float, float]] = None
        self._use: Optional[Tensor] = None
        self._patterns: Dict[str, float] = {}
        self._counted = -COUNT_EVERY
        self._axes: Optional[Tensor] = None
        # Whether this forward may admit a set, and what it admitted: the slot, the
        # row it came from and the places in it (praxis/fast_weights/hinge_weights/effort.py).
        self.admits = True
        self.newcomer: Optional[Tuple[int, int, Tensor]] = None
        self._talk: Optional[Dict[str, Tensor]] = None
        self._rehearsed: Optional[Tensor] = None
        self._tokens: Optional[Tuple[Tensor, Tensor, Optional[Tensor]]] = None
        self._meanings: Optional[Tensor] = None
        self._live: Optional[Tensor] = None
        self._held: Optional[Tensor] = None  # the values this forward reads
        self._wholes: Optional[Tensor] = None  # [K, D], one vector per set
        self._pending: Optional[Tuple[Tensor, ...]] = None
        self._owed: Optional[Tensor] = None
        self._read: Optional[Tuple[Tensor, Tensor]] = None
        self._spelled: Optional[Tensor] = None
        self._readings: Dict[str, float] = {}

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, sets={self.sets}, length={LENGTH}, span={SPAN}, "
            f"surprise={SURPRISE}, exchange={self.exchange}, "
            f"ghosts={self.judge is not None}, regrade={self.regrade}, "
            f"novelty={self.novelty}"
        )

    def members(self) -> Tensor:
        """Which members each set holds, ``[sets, LENGTH]``."""
        live = torch.arange(LENGTH, device=self.length.device) < self.length.view(-1, 1)
        return live & ~self.dropped if self.novelty else live

    # --- one forward -------------------------------------------------------------

    def hold_text(
        self, input_ids: Tensor, ends: Tensor, block_ids: Optional[Tensor]
    ) -> None:
        """The batch's tokens, the last one each position has read, and documents."""
        self._tokens = (input_ids, ends, block_ids)

    def begin(self) -> None:
        """Read every stored set once; the solve's loops share the result."""
        live = self.members()
        # A copy: the next set is written before this forward's backward pass runs.
        self._held = self.values.clone().to(self.member.weight.dtype)
        self._meanings = self._understand(self._held, live)
        self._live = live
        if self.exchange:
            mask = live.unsqueeze(-1).to(self._meanings.dtype)
            self._wholes = _unit_rms((self._meanings * mask).sum(1))

    def _understand(
        self, values: Tensor, live: Tensor, cached: Optional[int] = None
    ) -> Tensor:
        """What the map makes of each member of each set, ``[K, L, D]``, measured from
        the mean of them all (of the first ``cached`` sets, if given). What every set
        says is the same everywhere, and left in it drowns what one set says alone."""
        members = F.gelu(self.member(values))
        mask = live.unsqueeze(-1).to(members.dtype)
        mean = (members * mask).sum(1, keepdim=True) / mask.sum(
            1, keepdim=True
        ).clamp_min(1)
        # One size for every meaning, so only ``output`` decides how loud a read is.
        meanings = self.meaning(F.gelu(members + self.context(mean))) * mask
        shared = meanings[:cached].sum((0, 1)) / mask[:cached].sum().clamp_min(1)
        return _unit_rms(meanings - shared) * mask

    def converse(
        self, opening: Tensor, closed: Optional[Tensor] = None
    ) -> Tuple[Tensor, Tensor, Dict[str, Tensor], Tensor]:
        """Both sides' settled vectors, how they got there, and how far apart the two
        conversations stayed on the way, averaged over the hops.

        ``opening`` [..., D] is what the outer side starts from and keeps adding;
        ``closed`` [..., K] marks sets this conversation may not use."""
        opening = _unit_rms(opening)
        shut = self.length == 0
        shut = shut if closed is None else closed | shut
        held = self._wholes
        keys = F.normalize(self.look(held), dim=-1)
        some = (~shut).to(held.dtype)
        if some.dim() == 1:
            some = some.expand(*opening.shape[:-1], -1)
        outer = opening
        inner = _unit_rms(some @ held)
        unsettled = torch.ones_like(opening[..., :1], dtype=torch.bool)
        hops = torch.zeros_like(opening[..., 0])
        moves, breadths, costs = [], [], []
        last = torch.zeros_like(opening[..., 0])
        for hop in range(1, HOPS + 1):
            scale = math.sqrt(self.dim) / hop
            scores = scale * F.normalize(self.look(outer), dim=-1) @ keys.t()
            scores = scores.float().masked_fill(shut, float("-inf"))
            nothing = torch.zeros_like(scores[..., :1])
            near = torch.cat([scores, nothing], -1).softmax(-1)[..., :-1].to(held.dtype)
            heard = _unit_rms(self.turn(outer) + near @ held)
            said = _unit_rms(self.turn(inner) + opening)
            apart = ((heard - inner).square() + (said - outer).square()).float()
            costs.append(0.25 * (apart.mean(-1, keepdim=True) * unsettled).mean())
            with torch.no_grad():
                move = torch.maximum(
                    (heard - inner).norm(dim=-1), (said - outer).norm(dim=-1)
                ) / math.sqrt(self.dim)
                talking = unsettled.squeeze(-1)
                hops = hops + talking
                last = torch.where(talking, move.to(last.dtype), last)
                moves.append(last.mean())
                breadths.append(torch.special.entr(near.float()).sum(-1).exp().mean())
            inner = torch.where(unsettled, heard, inner)
            outer = torch.where(unsettled, said, outer)
            unsettled = unsettled & (move.unsqueeze(-1) > TOLERANCE)
        return (
            outer,
            inner,
            {
                "exchange_hops": hops.mean(),
                "exchange_gap_first": moves[0],
                "exchange_gap": moves[-1],
                "exchange_settled": 1.0 - unsettled.float().mean(),
                "exchange_breadth_first": breadths[0],
                "exchange_breadth": breadths[-1],
            },
            torch.stack(costs).mean(),
        )

    def forward(self, hidden_states: Tensor, record: bool) -> Tensor:
        """What the cache adds at every position, ``[B, T, D]``."""
        meanings, live = self._meanings, self._live
        if self.off:
            return torch.zeros_like(hidden_states)
        state = _unit_rms(hidden_states.to(meanings.dtype))
        answer = None
        if self.exchange and not self.silent:
            opening = state
            state, answer, talk, _ = self.converse(opening)
            if record:
                self._talk = talk
            if self.judge is not None:
                answer = self.judge(opening, answer, record)
        queries = F.normalize(self.query(state), dim=-1)
        keys = F.normalize(self.key(meanings), dim=-1)
        scale = math.sqrt(self.dim)
        scores = scale * torch.einsum("btd,kid->btki", queries, keys).float()
        scores = scores.masked_fill(~live, float("-inf"))
        some = self.length > 0
        # An empty slot is scored as if it had one member, then closed.
        inside = scores.masked_fill(~some.view(-1, 1), 0.0)
        whole = inside.logsumexp(-1) - live.sum(-1).clamp_min(1).float().log()
        whole = whole.masked_fill(~some, float("-inf"))
        none = torch.zeros_like(whole[..., :1])
        weight = torch.cat([whole, none], dim=-1).softmax(-1)[..., :-1]  # [B, T, K]
        if record and weight.requires_grad:
            weight.register_hook(self._bill(weight.detach(), self.born.clone()))
        share = inside.softmax(-1) * some.view(-1, 1)  # [B, T, K, L]
        if self.shuffled:
            meanings = self._another_sets(meanings)
        mix = (weight.unsqueeze(-1) * share).to(meanings.dtype)
        read = torch.einsum("btki,kid->btd", mix, meanings)
        out = self.output(read if answer is None else read + answer)
        if record:
            with torch.no_grad():
                size = out.detach().float().norm()
                size = size / hidden_states.detach().float().norm().clamp_min(1e-12)
                self._read = (size, weight.sum(-1).mean())
                self._use = weight.mean((0, 1))
        return out.to(hidden_states.dtype)

    def _another_sets(self, meanings: Tensor) -> Tensor:
        """Each live set's members replaced by the next live set's, repeated to fill."""
        full = self.length.nonzero().flatten()
        if len(full) < 2:
            return torch.zeros_like(meanings)
        donor = full.roll(1)
        live = self._live[donor]
        # Each donor's members first, in order, then repeated to fill.
        first = (~live).to(torch.uint8).argsort(dim=-1, stable=True)
        place = torch.arange(LENGTH, device=full.device) % live.sum(-1, keepdim=True)
        swapped = meanings.clone()
        swapped[full] = meanings[donor.view(-1, 1), first.gather(-1, place)]
        return swapped

    def _bill(self, weight: Tensor, born: Tensor):
        """A hook that adds up what each set was worth to this backward pass."""

        def hook(gradient: Tensor) -> None:
            worth = -(gradient.float() * weight).sum((0, 1))
            # A slot refilled since the forward owes nothing for its last tenant.
            worth = worth * (born == self.born)
            self._owed = worth if self._owed is None else self._owed + worth

        return hook

    def loss(self) -> Optional[Tensor]:
        """Nats per token to spell every member's text from its meaning, as a
        gradient only: the value is zero."""
        if self._meanings is None:
            return None
        text = self.text.clone()
        logits = self.spell(self._meanings.unsqueeze(2) * self.place)  # [K, L, SPAN, V]
        known = (text >= 0) & self._live.unsqueeze(-1)
        nats = F.cross_entropy(
            logits.flatten(0, 2).float(), text.clamp_min(0).flatten(), reduction="none"
        ).view_as(text)
        count = known.sum().clamp_min(1)
        with torch.no_grad():
            right = (logits.argmax(-1) == text) & known
            newest = (self.born == self.admitted) & (self.born > 0)
            fresh = known & newest.view(-1, 1, 1)
            self._spelled = torch.stack(
                [
                    right.sum() / count,
                    # The newest set has not been trained on yet.
                    (right & fresh).sum() / fresh.sum().clamp_min(1),
                    # What spelling the commonest token everywhere would get.
                    torch.bincount(text[known], minlength=1).max() / count,
                ]
            )
        loss = (nats * known).sum() / count
        if self.exchange:
            loss = loss + self.rehearse()
        return loss - loss.detach()

    def rehearse(self) -> Tensor:
        """One minus the cosine between what each member hears and what it should,
        opening with its state and then with its correction, its own set closed; plus
        how far apart the two conversations stayed, which is the cost of talking."""
        owner, _ = self._live.nonzero(as_tuple=True)
        members = self._held[self._live]
        state, correction = members[:, : self.dim], members[:, self.dim : 2 * self.dim]
        if len(owner) < 2:
            return state.sum() * 0.0
        closed = F.one_hot(owner, self.sets).bool()
        losses, gains, costs, answers = [], [], [], []
        for opening, target in ((state, correction), (correction, state)):
            _, heard, _, apart = self.converse(opening, closed)
            costs.append(apart)
            answers.append(heard.detach())
            right = F.cosine_similarity(heard.float(), target.float(), dim=-1)
            losses.append((1.0 - right).mean())
            with torch.no_grad():
                # Against another member's target: what answering alike would get.
                wrong = F.cosine_similarity(
                    heard.float(), target.float().roll(len(target) // 2, 0), dim=-1
                )
                gains.append((right - wrong).mean())
        self._rehearsed = torch.stack(gains)
        loss = 0.5 * (sum(losses) + sum(costs))
        if self.judge is not None:
            newest = int(self.admitted)
            seen = newest if self._taught_up_to is None else self._taught_up_to
            fresh = self.born[owner] > seen
            loss = loss + self.judge.lesson(state, correction, answers[0], fresh)
            self._taught_up_to = newest
        return loss

    # --- what stays ---------------------------------------------------------------

    def observe(
        self,
        hidden_states: Tensor,
        correction: Tensor,
        verdict: Tensor,
        surprise: Tensor,
        graded: Tensor,
        block_ids: Optional[Tensor],
        answer: Optional[Tensor] = None,
        seen: Optional[Tensor] = None,
    ) -> None:
        """Hold one loop's enclave values ``[B, T-1, ...]``; the exit loop's stay.
        ``surprise`` is in standard deviations of the verdict. To regrade, ``answer``
        [B, T, D] holds the unit inputs and ``seen`` [B, T-1, T] which each has read."""
        if not self.regrade:
            answer = seen = None
        self._pending = tuple(
            x.detach() if x is not None else None
            for x in (
                hidden_states,
                correction,
                verdict,
                surprise,
                graded,
                block_ids,
                answer,
                seen,
            )
        )

    @torch.no_grad()
    def release(self) -> None:
        """Settle the last backward's prices, admit one set, and read both out."""
        if self._pending is not None:
            if self._owed is not None and self._owed.isfinite().all():
                self.price.lerp_(self._owed.to(self.price.dtype), 1 - DECAY)
            self._owed = None
            self.newcomer = None
            if self._tokens is not None and self.admits:
                self._admit(*self._pending)
            if int(self.admitted) - self._counted >= COUNT_EVERY:
                self._count_patterns()
            self._readings = self._summarize()
        self._tokens = self._meanings = self._live = self._pending = None
        self._read = self._spelled = self._talk = self._rehearsed = None
        self._held = self._wholes = None

    def _admit(
        self,
        state: Tensor,
        correction: Tensor,
        verdict: Tensor,
        surprise: Tensor,
        graded: Tensor,
        block_ids: Optional[Tensor],
        answer: Optional[Tensor] = None,
        seen: Optional[Tensor] = None,
    ) -> None:
        enters = graded & (surprise > SURPRISE)
        rows, places = enters.nonzero(as_tuple=True)
        if len(rows) < FEWEST:
            return
        documents = rows if block_ids is None else block_ids[rows, places]
        _, owner, sizes = torch.unique(
            torch.stack([rows, documents], -1),
            dim=0,
            return_inverse=True,
            return_counts=True,
        )
        able = (sizes >= FEWEST).nonzero().flatten()
        if not len(able):
            return
        # A fixed sequence of draws, apart from the generator training uses.
        draw = torch.Generator().manual_seed(int(self.admitted) + 1)
        chosen = able[int(torch.randint(len(able), (1,), generator=draw))]
        rows, places = rows[owner == chosen], places[owner == chosen]
        if len(rows) > LENGTH:
            kept = surprise[rows, places].topk(LENGTH).indices.sort().values
            rows, places = rows[kept], places[kept]
        values = torch.cat(
            [
                _unit_rms(state[rows, places].float()),
                _unit_rms(correction[rows, places].float()),
                verdict[rows, places].float().unsqueeze(-1),
                surprise[rows, places].float().unsqueeze(-1),
            ],
            dim=-1,
        )
        if not values.isfinite().all():
            return
        if self.novelty:
            sifted = self._sift(values)
            if sifted is None:
                return
            slot, stays = sifted
            stays = stays.to(rows.device)
            rows, places, values = rows[stays], places[stays], values[stays]
        else:
            # Lowest price leaves, the oldest first among equals. Empty slots go
            # first. Regraded, the least surprising leaves.
            order = self.born.argsort(stable=True)
            worth = self.price
            if self.regrade:
                worth = self._surprises()
            worth = worth.masked_fill(self.length == 0, float("-inf"))
            slot = order[worth[order].argmin()]
            if self.regrade and self.length[slot] > 0:
                self._weigh_rules(worth, slot)
        others = self.length > 0
        others[slot] = False
        price = self.price[others].mean() if others.any() else self.price.new_zeros(())
        count = len(rows)
        if self.length[slot] > 0:
            self._let_go(slot)
        self.values[slot] = 0.0
        self.values[slot, :count] = values.to(self.values.dtype)
        self.text[slot] = -1
        self.text[slot, :count] = self._spans(rows, places + 1)
        if self.absorb:
            ends = self._tokens[1]
            gap = ends[rows, places + 1] - ends[rows, places]
            self.missed[slot] = 0
            self.missed[slot, :count] = gap.clamp(1, SPAN - 1)
        if self.regrade:
            self._keep_grading(slot, state, answer, seen, rows, places)
        self.length[slot] = count
        if self.novelty:
            self.dropped[slot] = False
        self.price[slot] = price
        self.admitted.add_(1)
        self.born[slot] = self.admitted[0]
        self.newcomer = (int(slot), int(rows[0]), places)

    def _let_go(self, slot: Any) -> None:
        """Empty ``slot``, remembering what left for the dashboard."""
        live = self.members()[slot]
        values = torch.zeros_like(self.values[slot])
        values[: int(live.sum())] = self.values[slot][live]
        self._ejected.append(
            (
                int(self.born[slot]),
                float(self.price[slot]),
                int(self.admitted[0] + 1 - self.born[slot]),
                int(live.sum()),
                values,
            )
        )
        self.length[slot] = 0
        if self.novelty:
            self.dropped[slot] = False

    def _sift(self, newcomer: Tensor) -> Optional[Tuple[int, Tensor]]:
        """Drop every member the rest of the cache can stand in for, the newcomer's
        own included, and find the newcomer a slot. Returns the slot and which of
        the newcomer's members stay, or None when it is refused."""
        held = self.members()
        sets = torch.arange(self.sets, device=held.device)
        owner = sets.view(-1, 1).expand_as(held)[held].cpu()
        side = slice(self.dim, 2 * self.dim)
        stored = self.values[held][:, side].float()
        count = len(newcomer)
        # The newcomer first: between exact copies, the one already held stays.
        keep, novelty = irreplaceable(torch.cat([newcomer[:, side].float(), stored]))
        stays, kept = keep[:count], keep[count:]
        arrived, novelty = novelty[:count], novelty[count:]
        born = self.born.cpu()
        slot, means = None, self._set_novelty(owner, kept, novelty)
        if int(stays.sum()) >= FEWEST:
            survivors = torch.bincount(owner[kept], minlength=self.sets)
            free = (survivors < FEWEST).nonzero().flatten()
            if len(free):
                # Empty slots were born at 0, so they go first.
                slot = int(free[born[free].argmin()])
            else:
                weakest = int(means.argmin())
                if float(means[weakest]) < float(arrived[stays].mean()):
                    slot = weakest
                    self._weigh_rules(means.to(self.price.device), slot)
        self._refused.append(float(slot is None))
        if slot is None:
            kept, novelty = irreplaceable(stored)
            means = self._set_novelty(owner, kept, novelty)
        else:
            self._arrived.append(float(arrived[stays].mean()))
        left_out = 0 if slot is None else int((~stays).sum())
        self._pruned.append(float((~kept).sum()) + left_out)
        gone = torch.zeros_like(held)
        gone[held] = ~kept.to(held.device)
        self.dropped |= gone
        full = (self.length > 0).cpu()
        if kept.any():
            age = (int(self.admitted) + 1 - born)[owner[kept]].float()
            self._novelty_age = _rank_agreement(novelty[kept], age)
        self._judged = (
            float(novelty[kept].mean()) if kept.any() else 0.0,
            (
                _rank_agreement(self.price.float().cpu()[full], means[full])
                if int(full.sum()) > 1
                else 0.0
            ),
        )
        small = (self.members().sum(-1) < FEWEST) & (self.length > 0)
        for k in small.nonzero().flatten().tolist():
            if k != slot:
                self._let_go(k)
        return None if slot is None else (slot, stays)

    def windows(self) -> Optional[Tuple[Tensor, Tensor, Tensor, Tensor]]:
        """The members whose text is whole, for the absorption check: tokens
        ``[N, SPAN]``, how many at the end were missed ``[N]``, and each one's set
        and place in it. None when there are none."""
        whole = self.members() & (self.text >= 0).all(-1) & (self.missed > 0)
        if not bool(whole.any()):
            return None
        slot, member = whole.nonzero(as_tuple=True)
        return self.text[whole], self.missed[whole], slot, member

    @torch.no_grad()
    def let_absorbed_go(
        self, slot: Tensor, member: Tensor, held: Tensor, usual: Tensor
    ) -> None:
        """Drop the members whose missed tokens no longer stand out to the model.

        ``held`` [N] is each member's lift (absorption.py), ``usual`` [N] the same
        on stretches of ordinary text; NaN marks a window too short to judge. A
        member whose lift is at or under the ordinary median leaves; a set left
        with fewer than ``FEWEST`` goes."""
        judged, measured = held.isfinite(), usual[usual.isfinite()]
        if not bool(judged.any()) or len(measured) == 0:
            return
        bar = measured.median()
        absorbed = judged & (held <= bar)
        checked = int(self.members().sum())
        self.dropped[slot[absorbed], member[absorbed]] = True
        self.promoted.add_(int(absorbed.sum()))
        small = (self.members().sum(-1) < FEWEST) & (self.length > 0)
        for k in small.nonzero().flatten().tolist():
            self._let_go(k)
        self._absorbed = (
            int(judged.sum()) / max(checked, 1),
            float(absorbed.sum() / judged.sum()),
            float(held[judged].median() - bar),
        )

    def _set_novelty(self, owner: Tensor, kept: Tensor, novelty: Tensor) -> Tensor:
        """Each set's mean novelty over the members that stay, ``[sets]``; 0 where
        none do."""
        total = torch.zeros(self.sets).index_add_(0, owner[kept], novelty[kept])
        count = torch.bincount(owner[kept], minlength=self.sets)
        return total / count.clamp_min(1)

    def _surprises(self) -> Tensor:
        """Each set's mean surprise to the enclave as it is now, ``[sets]``; 0 where
        there is no enclave to ask yet."""
        live = self.members()
        found = torch.zeros(live.shape, device=live.device)
        if self.grader and bool(self.grader[0].updates > 0) and live.any():
            found[live] = self.grader[0].regrade(
                self.graded_from[live], self.truth[live], self.rivals[live]
            )
        return (found * live).sum(1) / live.sum(1).clamp_min(1)

    def _weigh_rules(self, surprises: Tensor, slot: Tensor) -> None:
        """Read the surprise rule against the price rule, at one ejection."""
        full = self.length > 0
        price, surprise = self.price[full].float(), surprises[full].float()
        count = max(int(full.sum()) - 1, 1)
        rank = float((price < self.price[slot]).sum()) / count
        self._left.append((float(surprises[slot]), rank))
        self._judged = (float(surprise.mean()), _rank_agreement(price, surprise))

    def _keep_grading(
        self,
        slot: Tensor,
        state: Tensor,
        answer: Tensor,
        seen: Tensor,
        rows: Tensor,
        places: Tensor,
    ) -> None:
        """Store what the enclave needs to grade the newcomer's members again."""
        count = len(rows)
        draw = torch.Generator(device=seen.device).manual_seed(int(self.admitted) + 1)
        picks = torch.multinomial(
            seen[rows, places].float(), RIVALS, replacement=True, generator=draw
        )
        self.graded_from[slot] = 0.0
        self.truth[slot] = 0.0
        self.rivals[slot] = 0.0
        self.graded_from[slot, :count] = state[rows, places].float()
        self.truth[slot, :count] = answer[rows, places + 1].float()
        self.rivals[slot, :count] = answer[rows.view(-1, 1), picks].float()
        if self.grader and bool(self.grader[0].updates > 0):
            arrived = self.grader[0].regrade(
                self.graded_from[slot, :count],
                self.truth[slot, :count],
                self.rivals[slot, :count],
            )
            self._arrived.append(float(arrived.mean()))

    def _spans(self, rows: Tensor, places: Tensor) -> Tensor:
        """The ``SPAN`` tokens ending with the last one each position has read,
        -1 where they would leave its document or the row."""
        input_ids, ends, block_ids = self._tokens
        last = ends[rows, places].clamp(0, input_ids.shape[1] - 1)
        index = last.view(-1, 1) + torch.arange(1 - SPAN, 1, device=last.device)
        inside = index >= 0
        index = index.clamp_min(0)
        rows = rows.view(-1, 1)
        if block_ids is not None:
            inside = inside & (
                block_ids[rows, index] == block_ids[rows, last.view(-1, 1)]
            )
        tokens = input_ids[rows, index]
        return tokens.masked_fill(~inside | (tokens >= self.vocab), -1)

    @torch.no_grad()
    def _count_patterns(self) -> None:
        """How many distinct patterns go in, and how many the map tells apart."""
        self._counted = int(self.admitted)
        live = self.members()
        if not live.any():
            return
        values = self.values.to(self.member.weight.dtype)
        meanings = self._understand(values, live)
        mask = live.unsqueeze(-1).to(meanings.dtype)
        sets = ((meanings * mask).sum(1) / mask.sum(1).clamp_min(1))[self.length > 0]
        counts = torch.stack(
            [
                effective_count(values[live][:, self.dim : 2 * self.dim]),
                effective_count(meanings[live]),
                effective_count(sets),
            ]
        ).tolist()
        names = (
            "cache_patterns_stored",
            "cache_patterns_told_apart",
            "cache_patterns_sets",
        )
        self._patterns = dict(zip(names, counts))

    def _summarize(self) -> Dict[str, float]:
        full = self.length > 0
        count = full.sum().clamp_min(1)
        age = (self.admitted - self.born).float() * full
        price = self.price.float() * full
        readings: List[Tuple[str, Any]] = [
            ("cache_sets", full.sum()),
            ("cache_length", self.members().sum() / count),
            ("cache_age", age.sum() / count),
            ("cache_oldest", age.max()),
            ("cache_price", price.sum() / count),
            ("cache_worth_keeping", ((price > 0) & full).sum() / count),
        ]
        if self._read is not None:
            readings += [
                ("cache_read_size", self._read[0]),
                ("cache_taken", self._read[1]),
            ]
        if self._spelled is not None:
            readings += [
                ("cache_spelled", self._spelled[0]),
                ("cache_spelled_new", self._spelled[1]),
                ("cache_spelled_commonest", self._spelled[2]),
            ]
        if self._talk is not None:
            readings += list(self._talk.items())
        if self.judge is not None:
            readings += list(self.judge.readings().items())
        if self._rehearsed is not None:
            readings += [
                ("exchange_hears_correction", self._rehearsed[0]),
                ("exchange_hears_state", self._rehearsed[1]),
            ]
        numbers = torch.stack([value.float() for _, value in readings]).tolist()
        out = {name: number for (name, _), number in zip(readings, numbers)}
        out.update(self._patterns)
        if self._ejected:
            n = len(self._ejected)
            out["cache_ejected_age"] = sum(e[2] for e in self._ejected) / n
            out["cache_ejected_price"] = sum(e[1] for e in self._ejected) / n
            # Out before the rest of the cache has turned over once.
            out["cache_ejected_early"] = (
                sum(e[2] < self.sets for e in self._ejected) / n
            )
        rule = "novelty" if self.novelty else "surprise"
        if self._left:
            n = len(self._left)
            out[f"cache_{rule}_ejected"] = sum(e[0] for e in self._left) / n
            out["cache_ejected_price_rank"] = sum(e[1] for e in self._left) / n
        if self._arrived:
            out[f"cache_{rule}_new"] = sum(self._arrived) / len(self._arrived)
        if self._judged is not None:
            out[f"cache_{rule}_held"], out["cache_rules_agree"] = self._judged
        if self.novelty:
            out["cache_members"] = float(self.members().sum())
            if self._pruned:
                out["cache_pruned"] = sum(self._pruned) / len(self._pruned)
                out["cache_refused"] = sum(self._refused) / len(self._refused)
            if self._novelty_age is not None:
                out["cache_novelty_age"] = self._novelty_age
        if self.absorb:
            out["cache_promoted"] = float(self.promoted)
            if self._absorbed is not None:
                (
                    out["cache_absorb_checked"],
                    out["cache_absorbed"],
                    out["cache_absorb_gap"],
                ) = self._absorbed
        return out

    def get_metrics(self) -> Dict[str, float]:
        return dict(self._readings)

    # --- the dashboard -----------------------------------------------------------

    def _kinds(self, text: Tensor) -> List[float]:
        """Shares of letters, digits, white space and everything else in some text.
        The only thing said about it: this payload is published, and the text is not."""
        if self.byte_offset is None:
            return [0.0, 0.0, 0.0, 1.0]
        codes = [t - self.byte_offset for t in text[text >= 0].tolist()]
        letters = sum(65 <= c <= 90 or 97 <= c <= 122 or c >= 128 for c in codes)
        digits = sum(48 <= c <= 57 for c in codes)
        space = sum(c in (9, 10, 13, 32) for c in codes)
        total = max(len(codes), 1)
        rest = len(codes) - letters - digits - space
        return [round(x / total, 3) for x in (letters, digits, space, rest)]

    @torch.no_grad()
    def dashboard_snapshots(self) -> Dict[str, dict]:
        """The sets as places on a sphere: the top three principal axes of their
        meanings, with each new set of axes turned to match the last."""
        full = (self.length > 0).nonzero().flatten()
        if len(full) < 4:
            return {}
        dtype = self.member.weight.dtype
        gone = list(self._ejected)
        values = [self.values[full]]
        live = [self.members()[full]]
        if gone:
            values.append(torch.stack([e[4] for e in gone]))
            lengths = self.length.new_tensor([e[3] for e in gone])
            live.append(
                torch.arange(LENGTH, device=lengths.device) < lengths.view(-1, 1)
            )
        values, live = torch.cat(values).to(dtype), torch.cat(live)
        meanings = self._understand(values, live, len(full)).float()
        mask = live.unsqueeze(-1).float()
        wholes = (meanings * mask).sum(1) / mask.sum(1).clamp_min(1)
        center = wholes[: len(full)].mean(0)
        _, _, axes = torch.linalg.svd(wholes[: len(full)] - center, full_matrices=False)
        axes = axes[:3]
        if self._axes is not None:
            # The turn (Procrustes) that brings the new axes nearest the old.
            u, _, v = torch.linalg.svd(self._axes.to(axes) @ axes.t())
            axes = u @ v @ axes
        self._axes = axes
        places = F.normalize((wholes - center) @ axes.t(), dim=-1).cpu().tolist()
        stars = F.normalize((meanings - center) @ axes.t(), dim=-1).cpu()
        use = self._use if self._use is not None else torch.zeros_like(self.price)
        price, born, use = (
            x[full].cpu().tolist() for x in (self.price, self.born, use)
        )
        held = live[: len(full)].cpu()
        text, now = self.text[full].cpu(), int(self.admitted)
        rounded = lambda row: [round(v, 4) for v in row]
        sets = [
            {
                "id": born[i],
                "at": rounded(places[i]),
                "price": price[i],
                "use": use[i],
                "age": now - born[i],
                "kinds": self._kinds(text[i]),
                "members": [rounded(m) for m in stars[i][held[i]].tolist()],
            }
            for i in range(len(full))
        ]
        ejected = [
            {
                "id": e[0],
                "at": rounded(places[len(full) + j]),
                "price": e[1],
                "age": e[2],
            }
            for j, e in enumerate(gone)
        ]
        return {
            "support_constellation": {
                "sets": sets,
                "ejected": ejected,
                "capacity": self.sets,
                "admitted": now,
                "patterns": {
                    k[len("cache_patterns_") :]: v for k, v in self._patterns.items()
                },
            }
        }
