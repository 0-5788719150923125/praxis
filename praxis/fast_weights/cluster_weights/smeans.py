"""s-means: k-means in a few passes of small batches.

Plain mini-batch k-means wastes centers: many start in the same crowd, and those that
win nothing stay where they are. s-means spreads the first centers out, moves idle ones
to where the error is, and ends on the averages of its last pass:

1. *Seeding.* Centers are drawn in four rounds from a small sample, each point with a
   chance that grows with its distance to the nearest center so far, to the power 1.5.
2. *Batches.* Every batch pulls the centers toward the points they won, by a step that
   falls along a cosine.
3. *Revival.* Every five batches, a center that wins next to nothing is moved beside one
   that carries much of the error, and the two are pushed apart.
4. *Finish.* Each center becomes the mean of what it won in the last pass, later batches
   counting more. One that won little stays near where it was.

A port of the method and constants of github.com/suayptalha/s-means (Kocabay, Yüksel and
Yalçın 2026) to plain PyTorch:

    MIT License. Copyright (c) 2026 Suayp Talha Kocabay. Permission is hereby granted,
    free of charge, to any person obtaining a copy of this software and associated
    documentation files (the "Software"), to deal in the Software without restriction,
    including without limitation the rights to use, copy, modify, merge, publish,
    distribute, sublicense, and/or sell copies of the Software, and to permit persons to
    whom the Software is furnished to do so, subject to the following conditions: The
    above copyright notice and this permission notice shall be included in all copies or
    substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT
    WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
    OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
    SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF
    OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

import math
from typing import Tuple

import torch
from torch import Tensor

ROUNDS = 4
POWER = 1.5
# Batches between revivals, the share of the run they end at, and the share of an even
# split of the points below which a center counts as idle.
REVIVE_EVERY = 5
REVIVE_UNTIL = 0.85
IDLE = 0.1
# How far a revived pair is pushed apart, in root mean squared distances.
SPLIT = 0.55
KEEP = 0.85  # running average of the error and of the spread of the features
TILT = 0.35  # how much more the end of the last pass counts than its start
PRIOR = 0.2  # points' worth of say the old center keeps in the finish


def nearest(x: Tensor, centers: Tensor, rows: int = 8192) -> Tuple[Tensor, Tensor]:
    """The nearest center of each row of ``x``, and the squared distance to it."""
    size = centers.square().sum(-1)
    found = []
    for part in x.split(rows):
        distance = torch.addmm(size, part, centers.t(), alpha=-2.0)
        least, label = distance.min(-1)
        found.append((label, (least + part.square().sum(-1)).clamp_min(0)))
    return torch.cat([f[0] for f in found]), torch.cat([f[1] for f in found])


def _seeds(x: Tensor, k: int, draw: torch.Generator) -> Tensor:
    order = torch.randperm(len(x), generator=draw, device=x.device)
    sample = x[order[: max(4 * k, 512)]]
    centers = sample[: min(k, max(8, k // (2 * ROUNDS)))]
    distance = nearest(sample, centers)[1]
    step = max(1, math.ceil((k - len(centers)) / (ROUNDS - 1)))
    while len(centers) < k:
        chance = distance.clamp_min(1e-12) ** POWER + 1e-12
        picked = torch.multinomial(chance, min(step, k - len(centers)), generator=draw)
        centers = torch.cat([centers, sample[picked]])
        distance = torch.minimum(distance, nearest(sample, sample[picked])[1])
    return centers.clone()


def _law(n: int, k: int, d: int, passes: int) -> Tuple[int, float]:
    """The authors' fitted batch size and first step."""
    scale = 0.00439175 if d <= 16 else 0.035134
    batch = scale * k**0.134749 * n**0.876473 * passes**0.813344
    batch = min(n, max(1, 2 ** round(math.log2(max(batch, 1.0)))))
    step = 0.8244 * k**-0.4617 * batch**0.9003 * n**-0.4498 * passes**-0.1057
    return batch, min(1.0, max(1e-4, step))


@torch.no_grad()
def smeans(x: Tensor, k: int, passes: int = 3, seed: int = 0) -> Tensor:
    """``k`` centers ``[k, D]`` for the rows of ``x`` ``[N, D]``, ``N >= k``."""
    n, d = x.shape
    if n < k:
        raise ValueError(f"cannot make {k} clusters of {n} points")
    draw = torch.Generator(x.device).manual_seed(seed)
    centers = _seeds(x, k, draw)
    if n == k:
        return centers
    size, first = _law(n, k, d, passes)
    per_pass = math.ceil(n / size)
    steps = passes * per_pass
    usage, error = x.new_full((k,), 2.0**-16), x.new_zeros(k)
    spread = x.new_ones(d)
    last_sum, last_count = torch.zeros_like(centers), x.new_zeros(k)
    for step in range(steps):
        at = step % per_pass
        if at == 0:
            order = torch.randperm(n, generator=draw, device=x.device)
        batch = x[order[at * size : (at + 1) * size]]
        label, distance = nearest(batch, centers)
        total = torch.zeros_like(centers).index_add_(0, label, batch)
        count = torch.zeros_like(usage).index_add_(0, label, torch.ones_like(distance))
        middle = total.sum(0) / len(batch)
        between = (total - count.unsqueeze(-1) * middle).square().sum(0) / len(batch)
        spread.lerp_(between.clamp_min(1e-12), 1 - KEEP)
        error.mul_(KEEP).index_add_(0, label, distance, alpha=1 - KEEP)
        fall = 0.5 * (1 + math.cos(math.pi * step / steps))
        rate = first * (0.06 + 0.94 * fall**0.92)
        usage = (1 - rate) * usage + rate * count
        pull = (rate * count / usage.clamp_min(1e-30)).unsqueeze(-1)
        mean = total / count.clamp_min(1).unsqueeze(-1)
        centers = torch.where(pull > 0, centers.lerp(mean, pull), centers)
        if step >= steps - per_pass:
            weight = 1 - TILT + 2 * TILT * (at + 0.5) / per_pass
            last_sum.add_(total, alpha=weight)
            last_count.add_(count, alpha=weight)
        if (step + 1) % REVIVE_EVERY == 0 and step <= REVIVE_UNTIL * steps:
            _revive(centers, usage, error, spread, draw)
    share = (last_count / (last_count + PRIOR)).unsqueeze(-1)
    mean = last_sum / last_count.clamp_min(1e-12).unsqueeze(-1)
    return torch.where(share > 0, centers.lerp(mean, share), centers)


def _revive(
    centers: Tensor, usage: Tensor, error: Tensor, spread: Tensor, draw: torch.Generator
) -> None:
    """Move every idle center beside one drawn by its share of the error."""
    idle = usage < IDLE * usage.mean()
    count = min(int(idle.sum()), int((~idle).sum()))
    if count == 0:
        return
    k, d = centers.shape
    score = error.clamp_min(1e-12).log() + 0.35 * usage.clamp_min(1e-12).log()
    noise = torch.rand(k, generator=draw, device=usage.device).clamp_min(1e-30)
    score = (score - (-noise.log()).log()).masked_fill(idle, float("-inf"))
    source = score.topk(count).indices
    target = idle.nonzero().squeeze(-1)[:count]
    shape = spread.clamp_min(1e-10).sqrt()
    shape = shape / shape.square().mean().sqrt()
    sign = torch.rand((count, d), generator=draw, device=usage.device) < 0.5
    radius = SPLIT * (error[source] / (usage[source].clamp_min(1e-6) * d)).sqrt()
    push = radius.unsqueeze(-1) * torch.where(sign, -1.0, 1.0) * shape
    middle = centers[source]
    centers[target], centers[source] = middle + push, middle - push
    for value in (usage, error):
        half = 0.5 * value[source]
        value[target], value[source] = half, half
