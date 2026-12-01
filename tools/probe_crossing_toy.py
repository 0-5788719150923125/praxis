#!/usr/bin/env python3
"""A weight-tied loop with and without the crossing, on a task that needs depth.

The first trained test of next/figure_eight.md. The task is prefix sums: read a
string of bits and write, at every position, the parity of the bits so far. It is
the standard small test for loops that re-read their input (Schwarzschild et al.
2021, Bansal et al. 2022): a string of 24 bits is trained on, and longer strings
are solved, or not, by running more laps of the same weights.

One small convolutional loop, five ways of carrying the state from lap to lap:

    plain     the state as it is
    crossing  the state after the crossing: its last two laps meet the two laps
              before them, car by car, and each car is scaled by what is left
    point     the crossing with no extent: one lap meets the one lap two before it
    subtract  the state minus the state two laps earlier (what the crossing is not)
    random    cars destroyed at random, at the rate the crossing destroys them
    learned   the crossing with a learned road: the speed of each lane, sideways
              drift, slope, a speed per car, speed across the lane, and the blur
    many      three learned crossings, with the other lane 2, 3 and 4 laps back
    routed    four learned roads through one crossing; each car's road is a blend
              of them, weighted by a router that reads the car's own value
    picked    the same, each car taking exactly one road
    traffic   the blend, with a router that also reads the neighboring positions
    gate      no crossing: each car is scaled by a learned gate that reads the
              state and its neighbors (the standard rival of any learned carry)

Every arm starts from noise, re-reads the input every lap, and gets the same
noise added to its state every lap. Nothing else differs.

``--bank E`` replaces the loop's one block with a bank of E blocks whose weights
are blended for each string by a router that reads the carried state (SMEAR
style: every expert always contributes, none can be skipped). It adds capacity to
the function and none to the state. ``--double`` computes in float64.

What a collision does to a car, for the crossing, point and random arms
(``--effect``):

    destroy   the car is scaled toward zero by what it lost
    heat      what it lost becomes noise of the same energy on that car, and no
              other noise is added: the loop makes its own
    scatter   the car is turned by up to a quarter turn, magnitude kept
    spill     what it lost is deposited in the two neighboring positions

and, for the crossing arms only, effects that use the car it collided with (the
loss-weighted mean of its partners from the other lane):

    subtract  the partner is subtracted from the car, in proportion to the loss
    multiply  what the car lost is replaced by the car times its partner, as
              complex numbers: turned by the partner's angle, scaled by its size
    wreck     a collision leaves wreckage where it happened. On later laps it
              blocks cars that pass near that place, in its own lane and at half
              strength in the two neighboring lanes (positions), and it clears by
              a learned decay. How strongly it blocks is learned too
    matrix    nothing comes back at once. Each collision writes the outer
              product of the two cars into a small matrix kept at that position
              (fast weights), and every later lap adds that matrix applied to
              the current cars: what was destroyed returns when the state looks
              like the partner did

The random arm takes these too, as their control: cars are chosen at random at
the crossing's rate, and a chosen car's partner is the same car two laps
earlier (wreckage is left wherever a car was chosen).

    python tools/probe_crossing_toy.py                 # all arms, two seeds
    python tools/probe_crossing_toy.py --check         # the crossing against the
                                                       # car-by-car reference
"""

import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

R = 3.0  # radius of the disc, the bound kl_log_reinject uses for its noise
GAP = 2.26  # typical gap between K cars of a unit-scale state is GAP / sqrt(K)
PAIRWISE = ("subtract", "multiply", "matrix")  # effects that use the car collided with
WRECK_LAPS = 6  # laps of wreckage kept before it is dropped outright


def to_cars(state):
    """[batch, channels, positions] -> [batch * positions, cars, 2] on the disc."""
    b, c, n = state.shape
    x = state.permute(0, 2, 1).reshape(b * n, c)
    x = x / x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    pairs = x.reshape(b * n, c // 2, 2)
    r = pairs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return pairs * torch.clamp(R / r, max=1.0)


class Road(nn.Module):
    """A learned road through one crossing. At its starting values it is the
    fixed crossing: lane A east and lane B north at the same speed, flat."""

    def __init__(self, cars, sigma):
        super().__init__()
        self.speed_a = nn.Parameter(torch.zeros(1))  # log speed of lane A
        self.speed_b = nn.Parameter(torch.zeros(1))  # log speed of lane B
        self.drift_a = nn.Parameter(torch.zeros(1))  # sideways drift of lane A
        self.drift_b = nn.Parameter(torch.zeros(1))
        self.slope = nn.Parameter(torch.zeros(1))  # one lane climbing past the other
        self.shear = nn.Parameter(torch.zeros(1))  # speed across the lane
        self.car_speed = nn.Parameter(torch.zeros(cars))  # log speed of each car
        self.blur = nn.Parameter(torch.full((1,), math.log(sigma)))

    def read(self):
        return {
            "speed A": float(self.speed_a.exp()), "speed B": float(self.speed_b.exp()),
            "drift A": float(self.drift_a), "drift B": float(self.drift_b),
            "slope": float(self.slope), "shear": float(self.shear),
            "car speeds": (float(self.car_speed.exp().min()), float(self.car_speed.exp().max())),
            "blur": float(self.blur.exp()),
        }


class Roads(nn.Module):
    """Several learned roads through one crossing, and a router that gives each
    car its own. A road is six numbers: the car's speed when it is in lane A and
    in lane B, its sideways drift in each, how fast it climbs, and its blur. Road
    0 is the fixed crossing, roads 1 and 2 are the two mirror-image tilts that a
    single learned road settles into, and road 3 is close to an overpass: so
    little blur that almost nothing collides."""

    NAMES = ("square", "A faster", "B faster", "overpass")

    def __init__(self, channels, sigma, mode):
        super().__init__()
        cars = channels // 2
        self.mode, self.cars = mode, cars
        start = torch.zeros(4, 6)  # speed A, speed B (log), drift A, drift B, climb, blur (log)
        start[:, 5] = math.log(sigma)
        start[1, 0], start[1, 1] = 0.1, -0.1
        start[2, 0], start[2, 1] = -0.1, 0.1
        start[3, 5] = math.log(sigma * 0.1)
        self.roads = nn.Parameter(start)
        if mode == "traffic":
            self.router = nn.Conv1d(channels, cars * 4, 3, padding=1)
        else:
            self.weight = nn.Parameter(torch.zeros(cars, 2, 4))
            self.bias = nn.Parameter(torch.zeros(cars, 4))

    def forward(self, state, cars):
        """[N, K, 6] road numbers for every car, and the [N, K, 4] choice."""
        b, c, n = state.shape
        if self.mode == "traffic":
            logits = self.router(state).reshape(b, self.cars, 4, n).permute(0, 3, 1, 2)
            logits = logits.reshape(b * n, self.cars, 4)
        else:
            logits = torch.einsum("nkd,kdr->nkr", cars, self.weight) + self.bias
        choice = logits.softmax(-1)
        if self.mode == "picked":
            hard = F.one_hot(choice.argmax(-1), 4).float()
            choice = hard + choice - choice.detach()
        return choice @ self.roads, choice


def crossing_routed(a_cars, a_left, a_road, b_cars, b_left, b_road):
    """The crossing when every car drives its own road. Two cars meet according
    to both of their choices: lane A's car brings its lane-A speed and drift,
    lane B's car its lane-B ones, the climb is the difference of theirs, and the
    blur is the two blurs together."""
    w, k = len(a_cars), a_cars[0].shape[1]
    step = 2 * R / w
    pos = (torch.arange(w - 1, -1, -1, device=a_cars[0].device) - (w - 1) / 2) * step
    s = pos.repeat_interleave(k)
    a, b = torch.cat(a_cars, 1), torch.cat(b_cars, 1)
    la, lb = torch.cat(a_left, 1), torch.cat(b_left, 1)
    ra, rb = torch.cat(a_road, 1), torch.cat(b_road, 1)
    da = b[:, None, :, 0] - s[None, :, None]
    db = a[:, :, None, 0] - s[None, None, :]
    dh = a[:, :, None, 1] - b[:, None, :, 1]
    va, vb = ra[:, :, None, 0].exp(), rb[:, None, :, 1].exp()
    ux, uy = va - rb[:, None, :, 3], ra[:, :, None, 2] - vb
    uz = ra[:, :, None, 4] - rb[:, None, :, 4]
    dot = -da * ux + db * uy + dh * uz
    norm2 = ux**2 + uy**2 + uz**2 + 1e-6
    when = -dot / norm2
    miss2 = (da**2 + db**2 + dh**2 - dot**2 / norm2).clamp_min(0)
    x, y = s[None, :, None] + va * when, s[None, None, :] + vb * when
    blur2 = ((2 * ra[:, :, None, 5]).exp() + (2 * rb[:, None, :, 5]).exp()) / 2
    inside = (x**2 + a[:, :, None, 1] ** 2 <= R * R) & (y**2 + b[:, None, :, 1] ** 2 <= R * R)
    match = torch.exp(-miss2 / (4 * blur2)) * inside
    edges = [-math.inf, -step / 4, step / 4, math.inf]
    taken = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = match * ((when > lo) & (when <= hi))
        if detail:
            taken = taken + la[:, -k:, None] * m[:, -k:] * lb[:, None, :]
        keep_a = torch.log1p(-(m * lb[:, None, :]).clamp(max=0.999)).sum(2).exp()
        keep_b = torch.log1p(-(m * la[:, :, None]).clamp(max=0.999)).sum(1).exp()
        la, lb = la * keep_a, lb * keep_b
    if detail:
        return list(la.split(k, 1)), list(lb.split(k, 1)), taken, b
    return list(la.split(k, 1)), list(lb.split(k, 1))


def crossing(a_cars, a_left, b_cars, b_left, sigma, road=None, detail=False):
    """Lane A (W samples, oldest first) crosses lane B. Each sample is [N, K, 2]
    cars with [N, K] left of them. Encounters happen in three rounds, in the
    order the cars would meet: leading samples first. Within a round every car
    loses to all the cars it meets at once; what it loses is gone for the next
    round. Returns what is left of every car in both lanes.

    Two cars meet when, as both lanes move, they pass within a blur of each
    other. With a ``road`` the motion is learned: the separation of two cars at
    the start, and the velocity of one relative to the other, give the time and
    the distance of their closest approach.

    With ``detail`` it also returns, for lane A's newest sample, how much each of
    its cars lost to each car of lane B ([N, K, W * K]) and lane B's cars."""
    w, k = len(a_cars), a_cars[0].shape[1]
    step = 2 * R / w
    pos = (torch.arange(w - 1, -1, -1, device=a_cars[0].device) - (w - 1) / 2) * step
    s = pos.repeat_interleave(k)
    a, b = torch.cat(a_cars, 1), torch.cat(b_cars, 1)
    la, lb = torch.cat(a_left, 1), torch.cat(b_left, 1)
    da = b[:, None, :, 0] - s[None, :, None]
    db = a[:, :, None, 0] - s[None, None, :]
    dh = a[:, :, None, 1] - b[:, None, :, 1]
    if road is None:
        when = (da + db) / 2
        miss2 = (da - db) ** 2 / 2 + dh**2
        x = s[None, :, None] + when
        y = s[None, None, :] + when
    else:
        car = road.car_speed.exp().repeat(w)
        va = road.speed_a.exp() * car[None, :, None] * (1 + road.shear * a[:, :, None, 0])
        vb = road.speed_b.exp() * car[None, None, :] * (1 + road.shear * b[:, None, :, 0])
        ux, uy, uz = va - road.drift_b, road.drift_a - vb, road.slope
        dot = -da * ux + db * uy + dh * uz
        norm2 = ux**2 + uy**2 + uz**2 + 1e-6
        when = -dot / norm2
        miss2 = (da**2 + db**2 + dh**2 - dot**2 / norm2).clamp_min(0)
        x = s[None, :, None] + va * when
        y = s[None, None, :] + vb * when
        sigma = road.blur.exp()
    inside = (x**2 + a[:, :, None, 1] ** 2 <= R * R) & (y**2 + b[:, None, :, 1] ** 2 <= R * R)
    match = torch.exp(-miss2 / (4 * sigma**2)) * inside
    edges = [-math.inf, -step / 4, step / 4, math.inf]
    taken = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = match * ((when > lo) & (when <= hi))
        if detail:
            taken = taken + la[:, -k:, None] * m[:, -k:] * lb[:, None, :]
        keep_a = torch.log1p(-(m * lb[:, None, :]).clamp(max=0.999)).sum(2).exp()
        keep_b = torch.log1p(-(m * la[:, :, None]).clamp(max=0.999)).sum(1).exp()
        la, lb = la * keep_a, lb * keep_b
    if detail:
        return list(la.split(k, 1)), list(lb.split(k, 1)), taken, b
    return list(la.split(k, 1)), list(lb.split(k, 1))


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = nn.Conv1d(c, c, 3, padding=1)
        self.b = nn.Conv1d(c, c, 3, padding=1)

    def forward(self, x):
        return F.relu(x + self.b(F.relu(self.a(x))))


class Bank(nn.Module):
    """A bank of blocks blended into one, per string. Each expert is a full set
    of the block's weights. A router reads the carried state, averaged over
    positions, and the experts' weights are averaged with its weights before the
    block runs, so one blended block is applied."""

    def __init__(self, channels, experts):
        super().__init__()
        self.c, self.e = channels, experts
        shapes = [(channels, channels + 1)] + [(channels, channels)] * 4
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for out, inp in shapes:
            bound = 1 / math.sqrt(inp * 3)
            self.weights.append(nn.Parameter(torch.empty(experts, out, inp, 3).uniform_(-bound, bound)))
            self.biases.append(nn.Parameter(torch.empty(experts, out).uniform_(-bound, bound)))
        self.router = nn.Linear(channels, experts)
        self.seen = None  # set to a list to collect every call's blend weights

    def conv(self, x, i, blend):
        b, _, n = x.shape
        w = torch.einsum("be,eoik->boik", blend, self.weights[i])
        bias = blend @ self.biases[i]
        out = F.conv1d(x.reshape(1, -1, n), w.reshape(-1, w.shape[2], 3), padding=1, groups=b)
        return out.reshape(b, -1, n) + bias.unsqueeze(-1)

    def forward(self, carried, x):
        blend = self.router(carried.mean(-1)).softmax(-1)
        if self.seen is not None:
            self.seen.append(blend.detach())
        h = F.relu(self.conv(torch.cat([carried, x], 1), 0, blend))
        for i in (1, 3):
            h = F.relu(h + self.conv(F.relu(self.conv(h, i, blend)), i + 1, blend))
        return h


class Loop(nn.Module):
    # Share of cars the crossing leaves at each lap of its four-lap rhythm,
    # measured on a trained crossing arm; the random arm destroys at this rate.
    RHYTHM = (0.42, 0.40, 0.70, 0.71)

    def __init__(self, channels=32, arm="plain", blur=0.25, window=2, lag=2, effect="destroy",
                 bank=0):
        super().__init__()
        self.bank = Bank(channels, bank) if bank else None
        self.c, self.arm, self.effect = channels, arm, effect
        self.own_noise = effect == "heat" and arm in ("crossing", "point", "random")
        self.pairwise = effect in PAIRWISE
        if (self.pairwise or effect == "wreck") and arm not in ("crossing", "point", "learned", "random"):
            raise ValueError(f"the {effect} effect needs collisions: there are none in {arm}")
        if effect == "wreck":
            self.wreck_gain = nn.Parameter(torch.tensor([0.0]))  # sigmoid -> 0.5
            self.wreck_decay = nn.Parameter(torch.tensor([0.85]))  # sigmoid -> 0.7
        if effect == "matrix":
            self.fast_gain = nn.Parameter(torch.tensor([0.5]))
            self.fast_decay = nn.Parameter(torch.tensor([2.2]))  # sigmoid -> 0.9
        self.w = 1 if arm == "point" else window
        self.sigma = blur * GAP / math.sqrt(channels // 2)
        self.lags = [2, 3, 4] if arm == "many" else [lag]
        self.roads = nn.ModuleList(
            [Road(channels // 2, self.sigma) for _ in self.lags]
            if arm in ("learned", "many") else []
        )
        self.swap = None  # test-time only: "permute", "random" or "none"
        self.routing = (
            Roads(channels, self.sigma, arm) if arm in ("routed", "picked", "traffic") else None
        )
        self.usage = None  # share of cars on each road, last forward
        self.gate = nn.Conv1d(channels, channels // 2, 3, padding=1) if arm == "gate" else None
        self.recall = nn.Conv1d(channels + 1, channels, 3, padding=1)
        self.block = nn.Sequential(Res(channels), Res(channels))
        self.head = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1), nn.ReLU(), nn.Conv1d(channels, 2, 3, padding=1)
        )

    def forward(self, x, laps, reads=False, local=0):
        """``x`` is one input re-read every lap, or one frame per lap
        ([laps, strings, 1, positions]). ``local`` cuts the gradient every that
        many laps (1 = each lap is trained only by its own loss), so memory does
        not grow with the laps."""
        frames = x if x.dim() == 4 else None
        if frames is not None:
            x = frames[0]
        b, _, n = x.shape
        carried = torch.randn(b, self.c, n, device=x.device, dtype=x.dtype).clamp_(-R, R)
        outs, left_by_lap, cars_hist, left_hist, states = [], [], [], [], []
        self.fast, met, self.debris = None, None, []
        road_hist, picks = [], []
        for t in range(laps):
            if frames is not None:
                x = frames[t]
            if local and t % local == 0:
                carried = carried.detach()
                cars_hist = [c.detach() for c in cars_hist]
                road_hist = [c.detach() for c in road_hist]
                left_hist = [c.detach() for c in left_hist]
                states = [c.detach() for c in states]
            if self.bank is not None:
                state = self.bank(carried, x)
            else:
                state = self.block(F.relu(self.recall(torch.cat([carried, x], 1))))
            outs.append(self.head(state))
            if not self.own_noise:
                rms = state.pow(2).mean(1, keepdim=True).sqrt()
                state = state + self.sigma * rms * torch.randn_like(state)
            if self.arm == "plain":
                carried = state
            elif self.arm == "subtract":
                states.append(state)
                carried = state - states[-3] if len(states) >= 3 else state
                states = states[-3:]
            elif self.arm == "gate":
                left = torch.sigmoid(self.gate(state)).permute(0, 2, 1).reshape(b * n, self.c // 2)
                carried = self.after(state, left)
                if reads:
                    left_by_lap.append(float(left.mean()))
            elif self.arm == "random":
                keep = self.RHYTHM[t % 4] if t >= 3 else 1.0
                left = (torch.rand(b * n, self.c // 2, device=x.device) < keep).float()
                if self.pairwise:  # the partner is the same car, two laps earlier
                    cars_hist = (cars_hist + [to_cars(state)])[-3:]
                    if t >= 3:
                        same = torch.eye(self.c // 2, device=x.device, dtype=state.dtype)
                        met = [same.expand(b * n, -1, -1), cars_hist[0]]
                    carried = self.transformed(state, left, cars_hist[-1], met)
                elif self.effect == "wreck":
                    carried = self.wrecked(state, left, to_cars(state))
                else:
                    carried = self.after(state, left)
            else:
                span = max(self.lags) + self.w
                cars_hist.append(to_cars(state))
                left_hist.append(torch.ones(cars_hist[-1].shape[:2], device=x.device))
                cars_hist, left_hist = cars_hist[-span:], left_hist[-span:]
                if self.routing is not None:
                    road, choice = self.routing(state, cars_hist[-1])
                    road_hist = (road_hist + [road])[-span:]
                    picks.append(choice.detach().mean((0, 1)))
                for i, lag in enumerate(self.lags):
                    hi = len(cars_hist)
                    if hi < lag + self.w:
                        continue
                    lane_a, lane_b = slice(hi - self.w, hi), slice(hi - lag - self.w, hi - lag)
                    if self.routing is not None:
                        la, lb = crossing_routed(
                            cars_hist[lane_a], left_hist[lane_a], road_hist[lane_a],
                            cars_hist[lane_b], left_hist[lane_b], road_hist[lane_b],
                        )
                    else:
                        la, lb, *met = crossing(
                            cars_hist[lane_a], left_hist[lane_a], cars_hist[lane_b],
                            left_hist[lane_b], self.sigma,
                            self.roads[i] if len(self.roads) else None, self.pairwise,
                        )
                    left_hist[lane_b], left_hist[lane_a] = lb, la
                left = left_hist[-1]
                used = left
                if self.swap == "permute":  # the survivors, given to the wrong cars
                    used = left.gather(1, torch.rand_like(left).argsort(1))
                elif self.swap == "random":  # the same share, chosen at random
                    used = (torch.rand_like(left) < left.mean()).float()
                elif self.swap == "none":
                    used = torch.ones_like(left)
                if self.pairwise:
                    carried = self.transformed(state, used, cars_hist[-1], met)
                elif self.effect == "wreck":
                    carried = self.wrecked(state, used, cars_hist[-1])
                else:
                    carried = self.after(state, used)
                if reads:
                    left_by_lap.append(float(left.mean()))
        if picks:
            self.usage = torch.stack(picks).mean(0)
        return (outs, left_by_lap) if reads else outs


def _after(self, state, left):
    """What is carried on, given how much is left of each car ([N, cars])."""
    b, c, n = state.shape
    cars = state.permute(0, 2, 1).reshape(b * n, c // 2, 2)
    keep = left.unsqueeze(-1)
    if self.effect == "destroy":
        out = cars * keep
    elif self.effect == "heat":
        size = cars.norm(dim=-1, keepdim=True)
        # The small constant keeps the square root's slope finite at an untouched car.
        heat = (1 - keep**2 + 1e-6).clamp_min(1e-6).sqrt() * size * torch.randn_like(cars) / math.sqrt(2)
        out = cars * keep + heat
    elif self.effect == "scatter":
        turn = (1 - left) * math.pi / 2
        cos, sin = turn.cos(), turn.sin()
        out = torch.stack(
            [cars[..., 0] * cos - cars[..., 1] * sin, cars[..., 0] * sin + cars[..., 1] * cos], -1
        )
    else:  # spill
        lost = (cars * (1 - keep)).reshape(b, n, c).permute(0, 2, 1)
        spread = (F.pad(lost, (1, 0))[..., :-1] + F.pad(lost, (0, 1))[..., 1:]) / 2
        return (cars * keep).reshape(b, n, c).permute(0, 2, 1) + spread
    return out.reshape(b, n, c).permute(0, 2, 1)


def _transformed(self, state, left, cars_now, met):
    """What is carried on when a collision changes a car by its partner.
    ``met`` is what the crossing reports: how much each car lost to each car of
    the other lane, and that lane's cars. Empty before the crossing starts."""
    b, c, n = state.shape
    k = c // 2
    cars = state.permute(0, 2, 1).reshape(b * n, k, 2)
    if not met:
        return state
    taken, others = met
    size = state.pow(2).mean(1).sqrt().reshape(b * n, 1, 1).clamp_min(1e-6)
    lost = (1 - left).unsqueeze(-1)
    if self.effect == "matrix":
        flat = cars_now.reshape(b * n, c)
        back = 0.0
        if self.fast is not None:
            back = (self.fast @ flat.unsqueeze(-1)).reshape(b * n, k, 2)
        w = others.shape[1] // k
        write = torch.einsum("nij,nix,njy->nixjy", taken, cars_now, others)
        write = write.reshape(b * n, k, 2, w, k, 2).sum(3).reshape(b * n, c, c)
        decay = torch.sigmoid(self.fast_decay)
        self.fast = write if self.fast is None else decay * self.fast + write
        out = cars * left.unsqueeze(-1) + self.fast_gain * size * back
        return out.reshape(b, n, c).permute(0, 2, 1)
    share = taken / taken.sum(-1, keepdim=True).clamp_min(1e-4)
    partner = torch.einsum("nij,njx->nix", share, others)  # on the disc, unit-scale state
    if self.effect == "subtract":
        out = cars - lost * partner * size
    else:  # multiply
        px, py = partner[..., 0] / math.sqrt(2), partner[..., 1] / math.sqrt(2)
        turned = torch.stack(
            [cars[..., 0] * px - cars[..., 1] * py, cars[..., 0] * py + cars[..., 1] * px], -1
        )
        out = cars * left.unsqueeze(-1) + lost * turned
    return out.reshape(b, n, c).permute(0, 2, 1)


def _wrecked(self, state, left, cars_now):
    """Destruction, plus the wreckage of earlier laps blocking cars near it."""
    b, c, n = state.shape
    k = c // 2
    gain, decay = torch.sigmoid(self.wreck_gain), torch.sigmoid(self.wreck_decay)
    here = cars_now.reshape(b, n, k, 2)
    log_keep = 0.0
    for age, (where, amount) in enumerate(reversed(self.debris), start=1):
        for shift, share in ((0, 1.0), (1, 0.5), (-1, 0.5)):  # own lane, then the neighbors
            w, a = where, amount
            if shift:
                w, a = torch.roll(w, shift, 1), torch.roll(a, shift, 1).clone()
                a[:, 0 if shift == 1 else -1] = 0  # nothing spills in from past the ends
            near = torch.exp(-(here[:, :, :, None] - w[:, :, None]).pow(2).sum(-1) / (4 * self.sigma**2))
            block = share * gain * decay**age * near * a[:, :, None]
            log_keep = log_keep + torch.log1p(-block.clamp(max=0.999)).sum(-1)
    self.debris = (self.debris + [(here, (1 - left).reshape(b, n, k))])[-WRECK_LAPS:]
    keep = left if isinstance(log_keep, float) else left * log_keep.exp().reshape(b * n, k)
    cars = state.permute(0, 2, 1).reshape(b * n, k, 2) * keep.unsqueeze(-1)
    return cars.reshape(b, n, c).permute(0, 2, 1)


Loop.after = _after
Loop.transformed = _transformed
Loop.wrecked = _wrecked


def batch(n, size, device, gen):
    bits = torch.randint(0, 2, (size, n), generator=gen, device=device)
    return (bits.to(torch.get_default_dtype()) * 2 - 1).unsqueeze(1), bits.cumsum(1) % 2


@torch.no_grad()
def score(model, n, laps_list, device, gen, size=512):
    x, y = batch(n, size, device, gen)
    outs = model(x, max(laps_list))
    return [float((outs[t - 1].argmax(1) == y).all(1).float().mean()) for t in laps_list]


def train(arm, seed, args, device):
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    model = Loop(args.channels, arm, args.blur, args.window, effect=args.effect,
                 bank=args.bank).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    t0 = time.time()
    for step in range(args.steps):
        x, y = batch(args.bits, args.batch, device, gen)
        outs = model(x, args.laps, local=args.local)
        first = 0 if args.local else args.laps // 2  # a cut chain needs a loss at every lap
        loss = sum(F.cross_entropy(o, y) for o in outs[first:]) / (args.laps - first)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    test_gen = torch.Generator(device=device).manual_seed(10_000 + seed)
    rows = {}
    for n in (args.bits, 4 * args.bits, 8 * args.bits):
        laps_list = sorted({args.laps, 4 * args.laps, 8 * args.laps, 16 * args.laps})
        size = 512 if n <= 4 * args.bits else 128
        rows[n] = (laps_list, score(model, n, laps_list, device, test_gen, size))
    left = []
    if arm in ("crossing", "point", "learned", "many", "routed", "picked", "traffic", "gate"):
        with torch.no_grad():
            x, _ = batch(args.bits, 256, device, test_gen)
            left = model(x, 2 * args.laps, reads=True)[1]
    train.last_model = model
    return loss.item(), rows, left, time.time() - t0


def swap_test(args, device):
    """Is the crossing's choice of cars used? Loops are trained as usual. Then,
    at test time only, what the crossing leaves is given to the wrong cars
    (permute), or the same share is destroyed at random, or nothing is. A loop
    trained with random destruction is also run with the crossing in its place."""
    n, laps = 4 * args.bits, 8 * args.laps
    print(f"share of {n}-bit strings solved at {laps} laps, trained one way and run another")
    for arm in ("crossing", "random"):
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            loss, _, _, secs = train(arm, seed, args, device)
            model = train.last_model
            cells = []
            runs = [("as trained", arm, None)]
            if arm == "crossing":
                runs += [("survivors to the wrong cars", arm, "permute"),
                         ("same share at random", arm, "random"), ("nothing destroyed", arm, "none")]
            else:
                runs += [("the crossing in its place", "crossing", None),
                         ("nothing destroyed", "crossing", "none")]
            for name, run_arm, swap in runs:
                model.arm, model.swap = run_arm, swap
                gen = torch.Generator(device=device).manual_seed(10_000 + seed)
                cells.append(f"{name}: {score(model, n, [laps], device, gen, 256)[0]:.2f}")
            print(f"{arm}, seed {seed} (loss {loss:.4f}, {secs:.0f}s)   " + "   ".join(cells),
                  flush=True)


def check(device):
    """The three-round crossing against the car-by-car reference in
    probe_tube_crossing.py, on the same clouds."""
    import importlib.util
    from pathlib import Path

    import numpy as np

    spec = importlib.util.spec_from_file_location(
        "tube", Path(__file__).with_name("probe_tube_crossing.py"))
    tube = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tube)
    rng = np.random.default_rng(0)
    w, k = 2, 16
    sigma = 0.25 * GAP / math.sqrt(k)

    def gauss():
        c = rng.normal(0, 1, (w, k, 2))
        r = np.linalg.norm(c, axis=-1, keepdims=True)
        return c * np.minimum(1, R / r)

    def both(a, b):
        ref = tube.annihilate(a, b, sigma, R)[0].mean()
        ta = [torch.tensor(a[i], dtype=torch.float32)[None] for i in range(w)]
        tb = [torch.tensor(b[i], dtype=torch.float32)[None] for i in range(w)]
        ones_a = [torch.ones(1, a.shape[1]) for _ in range(w)]
        ones_b = [torch.ones(1, b.shape[1]) for _ in range(w)]
        got = torch.cat(crossing(ta, ones_a, tb, ones_b, sigma)[0], 1).mean()
        return ref, float(got)

    print("share of lane A left: car-by-car reference, then the three-round version")
    cases = {"same cloud": [], "unrelated clouds": [], "one sample out of step": []}
    for _ in range(40):
        a = gauss()
        cases["same cloud"].append(both(a, a.copy()))
        cases["unrelated clouds"].append(both(a, gauss()))
        cases["one sample out of step"].append(both(a, np.roll(a, 1, axis=0)))
    for name, pairs in cases.items():
        ref, got = np.mean(pairs, 0)
        print(f"   {name:<24} {ref:.2f}   {got:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default="plain,crossing,point,subtract,random")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bits", type=int, default=24)
    ap.add_argument("--laps", type=int, default=12)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--blur", type=float, default=0.25)
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--effect", default="destroy", choices=["destroy", "heat", "scatter", "spill", "wreck", *PAIRWISE])
    ap.add_argument("--local", type=int, default=0,
                    help="cut the gradient every this many laps (1 = each lap alone)")
    ap.add_argument("--bank", type=int, default=0, help="blend this many expert blocks per string")
    ap.add_argument("--double", action="store_true", help="compute in float64")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--swap-test", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if args.double:
        torch.set_default_dtype(torch.float64)
    if args.check:
        return check("cpu")
    if args.swap_test:
        return swap_test(args, device)
    print(f"prefix sums: train on {args.bits} bits with {args.laps} laps, {args.steps} steps, "
          f"{args.channels} channels ({args.channels // 2} cars), blur {args.blur}, "
          f"effect {args.effect}, {f'gradient cut every {args.local} laps' if args.local else 'backprop through all laps'}, "
          f"{f'bank of {args.bank}' if args.bank else 'one block'}, "
          f"{'float64' if args.double else 'float32'}, on {device}")
    print("share of strings with every bit right")
    summary = {}
    for arm in args.arms.split(","):
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            loss, rows, left, secs = train(arm, seed, args, device)
            print(f"\n{arm}, seed {seed}: final loss {loss:.4f} ({secs:.0f}s)", flush=True)
            for n, (laps_list, acc) in rows.items():
                print(f"   {n:>3} bits   " + "   ".join(
                    f"{t} laps: {a:.2f}" for t, a in zip(laps_list, acc)))
                summary.setdefault(arm, {}).setdefault(n, []).append(acc)
            if left:
                print("   share of cars left after the crossing, by lap: "
                      + " ".join(f"{x:.2f}" for x in left))
            if train.last_model.bank is not None:
                # Read at the training length: past it a drifting state saturates the router.
                bank = train.last_model.bank
                bank.seen = []
                with torch.no_grad():
                    x, _ = batch(args.bits, 256, device,
                                 torch.Generator(device=device).manual_seed(5))
                    train.last_model(x, args.laps)
                blends = torch.stack(bank.seen)  # [laps, strings, experts]
                bank.seen = None
                share = blends.mean((0, 1))
                top = share.sort(descending=True).values
                print(f"   expert blend: largest {top[0]:.2f}, smallest {top[-1]:.3f}, "
                      f"experts above 1%: {int((share > 0.01).sum())} of {len(share)}, "
                      f"one string's top expert {blends.max(-1).values.mean():.2f}")
            routing = train.last_model.routing
            if routing is not None:
                use = train.last_model.usage.tolist()
                print("   share of cars on each road: " + ", ".join(
                    f"{name} {u:.2f}" for name, u in zip(Roads.NAMES, use)))
                for name, r in zip(Roads.NAMES, routing.roads.detach().cpu()):
                    print(f"   road '{name}': speed A {r[0].exp():.2f}, speed B {r[1].exp():.2f}, "
                          f"drift A {r[2]:+.2f}, drift B {r[3]:+.2f}, climb {r[4]:+.2f}, "
                          f"blur {r[5].exp():.3f}")
            for lag, road in zip(train.last_model.lags, train.last_model.roads):
                r = road.read()
                print(f"   road, other lane {lag} laps back: " + ", ".join(
                    f"{k} {v[0]:.2f} to {v[1]:.2f}" if isinstance(v, tuple) else f"{k} {v:.2f}"
                    for k, v in r.items()))
    print(f"\nmean over {args.seeds} seeds (lowest seed in brackets)")
    for arm, by_n in summary.items():
        for n, accs in by_n.items():
            accs = torch.tensor(accs)
            print(f"   {arm:<9} {n:>3} bits   " + "   ".join(
                f"{t} laps: {m:.2f} [{lo:.2f}]"
                for t, m, lo in zip(laps_list, accs.mean(0), accs.min(0).values)))


if __name__ == "__main__":
    main()
