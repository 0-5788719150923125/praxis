"""How many distinguishable predictive states does a model express?

The research paper's scaling charts put "patterns to express" on an axis. This
is that axis, read from the model's own predictions (next/predictive_states.md).
Counting n-grams cannot do it: the n-grams are fixed by the text, not the model,
and any model can reach a short one. What separates models is how many
contexts they tell apart, and with what confidence.

THE STATES. On the validation batch's own forward, each scored position gives a
next-token distribution. Two distributions are one state when their Hellinger
distance ``sqrt(1 - sum sqrt(p q))`` is within ``eps``: a bounded metric whose
pairwise matrix is one matmul of square-root probabilities. A greedy ``eps``-net
over the positions (each uncovered position opens a state, and every position
within ``eps`` of it joins) counts the states at that resolution.

ONLY STATES THAT BEAT THE CONSENSUS COUNT. A state's prediction is the mean of
its members'. It counts only when it gives its members' actual next tokens a
lower log-loss than the sample's marginal does (the mean prediction over every
position, the consensus). Confident and wrong is not a pattern, and neither is
a restatement of the average.

THE READS:

    val_state_count      states that beat the consensus at REFERENCE_EPS, over
                         the positions read: 0 for a model that says one thing
                         everywhere (its one state is the consensus), toward 1
                         when every position is its own winning state.
    val_state_dimension  slope of log(states) against log(1/eps) over
                         EPS_LADDER, on at least MIN_RUNGS rungs short of
                         saturation: the box-counting dimension of the
                         predictions. It counts every state, winning or not,
                         since it reads the geometry of the prediction set. A
                         code with K effective components covers like
                         (1/eps)^K, so this reads K off the outputs.

Both are read on exactly ROWS positions, so values compare across batches and
runs; a batch with fewer scored positions is skipped. The count is a fixed-sample
read, not an estimate of the total: on a trained byte model it still grows with
the sample (0.33, 0.25 and 0.18 of 1024, 2048 and 4096 positions), while the
dimension holds near 2.1 to 2.3. Vocabularies above
MAX_VOCAB are skipped too (the square-root matrix would be ROWS x vocab).
"""

import math
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

# Positions read per batch. Pairwise distances are ROWS^2, and the count is
# bounded by ROWS, so it is fixed rather than "up to".
ROWS = 2048
# Hellinger resolutions, coarse to fine (a factor of sqrt(2) apart), and the
# one the count is reported at. Definitions of the read, never tuned per run.
EPS_LADDER = (0.5, 0.354, 0.25, 0.177, 0.125, 0.088, 0.0625)
REFERENCE_EPS = 0.25
# A rung counts toward the dimension only while the net has room to grow:
# above this fraction of ROWS the count is sample-limited, not model-limited.
SATURATION = 0.5
# Rungs a slope needs. Two can straddle the one scale where near-identical
# predictions (an untrained model's) first split, and read a jump as a slope.
MIN_RUNGS = 3
MAX_VOCAB = 4096


def _positions(
    logits: Tensor, labels: Tensor, aligned: bool, pad_id: Optional[int]
) -> Optional[tuple]:
    """Probabilities ``[ROWS, V]`` (float32) and their targets ``[ROWS]``, or
    None when the batch has fewer than ROWS scored positions."""
    if logits is None or labels is None or logits.dim() != 3:
        return None
    if logits.size(-1) > MAX_VOCAB:
        return None
    if not aligned:
        logits = logits[..., :-1, :]
    if logits.shape[:-1] != labels.shape:
        return None
    flat = logits.detach().reshape(-1, logits.size(-1))
    targets = labels.reshape(-1)
    keep = targets != -100
    if pad_id is not None:
        keep &= targets != pad_id
    index = keep.nonzero().squeeze(-1)
    if index.numel() < ROWS:
        return None
    # Evenly spaced across the batch, so every row and depth of context shows.
    index = index[torch.linspace(0, index.numel() - 1, ROWS).long()]
    probs = F.softmax(flat[index].float(), dim=-1)
    return probs, targets[index]


def hellinger_matrix(probs: Tensor) -> Tensor:
    """Pairwise Hellinger distances of ``[n, V]`` distributions."""
    root = probs.clamp_min(0).sqrt()
    affinity = (root @ root.T).clamp(0.0, 1.0)
    return (1.0 - affinity).clamp_min(0).sqrt()


def greedy_net(distance: Tensor, eps: float) -> Tensor:
    """State index of each position under a greedy ``eps``-net, in order."""
    n = distance.size(0)
    state = torch.full((n,), -1, dtype=torch.long)
    near = distance <= eps
    count = 0
    for i in range(n):
        if state[i] >= 0:
            continue
        joins = near[i] & (state < 0)
        state[joins] = count
        count += 1
    return state


def winning_states(probs: Tensor, targets: Tensor, state: Tensor) -> int:
    """States whose mean prediction beats the marginal on their members."""
    count = int(state.max()) + 1
    members = torch.zeros(count, probs.size(0), dtype=probs.dtype)
    members[state, torch.arange(probs.size(0))] = 1.0
    sizes = members.sum(dim=1, keepdim=True)
    centers = members @ probs / sizes
    marginal = probs.mean(dim=0)
    tiny = torch.finfo(probs.dtype).tiny
    own = -centers[state, targets].clamp_min(tiny).log()
    consensus = -marginal[targets].clamp_min(tiny).log()
    gain = torch.zeros(count, dtype=probs.dtype).index_add_(0, state, consensus - own)
    return int((gain > 0).sum())


def dimension(counts: List[int], ladder=EPS_LADDER) -> Optional[float]:
    """Least-squares slope of log count on log(1/eps), unsaturated rungs only."""
    points = [
        (math.log(1.0 / eps), math.log(c))
        for eps, c in zip(ladder, counts)
        if 1 < c <= SATURATION * ROWS
    ]
    if len(points) < MIN_RUNGS:
        return None
    mx = sum(x for x, _ in points) / len(points)
    my = sum(y for _, y in points) / len(points)
    sxx = sum((x - mx) ** 2 for x, _ in points)
    if sxx <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in points) / sxx


@torch.no_grad()
def state_probe(
    logits: Tensor,
    labels: Tensor,
    aligned: bool = False,
    pad_id: Optional[int] = None,
) -> Dict[str, float]:
    """The predictive-state reads for one batch's logits, keyed as logged
    (``val_state_*``). Empty when the batch cannot be read."""
    read = _positions(logits, labels, aligned, pad_id)
    if read is None:
        return {}
    probs, targets = (t.cpu() for t in read)
    distance = hellinger_matrix(probs)
    nets = [greedy_net(distance, eps) for eps in EPS_LADDER]
    stats = {
        "val_state_count": winning_states(
            probs, targets, nets[EPS_LADDER.index(REFERENCE_EPS)]
        )
        / ROWS
    }
    slope = dimension([int(net.max()) + 1 for net in nets])
    if slope is not None:
        stats["val_state_dimension"] = slope
    return stats
