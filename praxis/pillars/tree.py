"""The bias-variance tree: the tradeoff's two marginal curves, hung on a pole in
a room.

Height is error and distance from the pole is complexity. A strand is one
tradeoff: a rope of bias and a branch of variance leaving the pole in the same
direction, with a light where they cross. Ropes hang from the top and are tied
off further out; the nearest run on past the eye.

Branches come up from the floor through the pole, droop, and reach their light,
the near ones drawn heavier and darker than the far. Past its light a branch has
K points to spend, the size of a normal draw, and a point covers the same
distance everywhere. It finishes its bough and grows on outward, and if it lasts
until an edge of the room it crawls along that: two walls meeting in a corner, a
counter, a door ajar on its hinge. Which edge it takes is free. High on the right
only a few are shown past their lights, and those are cut short. Of the room itself
only the door and the counter are drawn, each edge once and lightly in red, behind
everything nearer; the rest shows only where a line got that far.

The pole is a black core that ends at its foot and its tip, while red and blue run on.
It splits the picture: left of it strands are few, right of it they are dense, and blue
and red trade places. On the left only the blue ropes are drawn, and a few red lines
climb the pole to pair with the many blue ones across it. On the right every strand
shows its blue bough and one in three its red rope, tied off at the door if it gets there, and straight red arms hold the tree
up, like the wire ones of an artificial tree: they leave the pole in levels, each tipped
toward the eye so its round is seen as a fan. Blue carries the tree on both sides. A
garland goes around the whole tree at an even pitch, from light to light, heavier the
nearer it is and parted from what it passes in front of. On the left it hangs like wire
over a town, in short whipping spans at the far side and long even ones behind, and a
few of the widest drag, with up to twice the wire in them; on the right it is lightning.
The ink along it is one size but two distributions: normal about the wire, and heavy-
tailed about the lightning.

A few red bulbs hang among the ink on the left, the other color on the blue side.

The whole layout is drawn from one key, the hash of the run being written about, so
a run has one tree and no two runs share it.

Output: ``research/tree.tex``, with the drawing as ``\\paperTree``.

Entry point: :func:`export_tree`, driven by :mod:`praxis.pillars.build`.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

from praxis.pillars.geometries import RESEARCH_DIR, runs_newest_first

OUT_TEX = os.path.join(RESEARCH_DIR, "tree.tex")

TIERS, ROPES = 8, 11
FROZEN = 0.77  # share of the strands that grow to the right of the pole
SMALLEST, GROWTH, LARGEST = 0.16, 1.36, 1.3  # the largest clears the floor
STEEPNESS = 0.7  # height of one unit of error, in units of complexity
TOP = 3.8  # error at the pole, where every rope starts
AWAY, ABOVE, FLOOR = 4.0, 2.0, -1.75  # the eye: to the pole, the top, the floor
CEILING = 2.75
NEAR = 0.35  # closest a line comes to the eye
ZOOM = 8.0
FRAME = (6.0, -3.75, 4.1)  # half width, bottom and top, in cm

CORNER = (-1.75, 6.9)  # where the walls meet: across, and off from the eye
TURN = math.radians(20)  # how far the room is turned from square to the eye
DOOR = (3.95, 5.05, 2.95)  # along the right wall from the corner, and its height
AJAR = math.radians(62)
COUNTER = (1.1, 3.3, 1.0, 0.62)  # along the left wall, its height and depth
SKETCH = (  # the edges drawn for their own sake: the doorway, the door, the counter
    ("hinge foot", "hinge head", "latch head", "latch foot"),
    ("hinge head", "door head", "door foot", "hinge foot"),
    ("counter foot", "counter edge", "counter end edge", "counter end foot"),
    ("counter edge", "counter back", "counter end back", "counter end edge"),
)
POINT = 0.045  # distance a red line covers per point, everywhere in the room
REACH = 46  # one standard deviation of K, the points a line has past its light
WOBBLE = 0.03  # how far lines along one edge disagree
TURNS, STEPS = 4, 7  # loops of the garland, and places to anchor it on each
KINK = (0.13, 0.04)  # lightning on the right: between kinks, and how far one strays
HEAVY = 1.5  # its width at the pole's distance, in points
CLIMB = 0.35  # how far from the pole the branches leave the floor
CORE = 1.8  # width of the line down the pole, in points
POLE = (-1.58, 1.86)  # its foot and its tip, short of where red and blue run on to
INK = 1000  # drops of ink
PLANET = 1.35  # width of one at the pole's distance, in points
BULBS = (23, 3.5)  # red ones among the ink on the left, and their width, in points
BAND = (0.06, 0.055)  # spread of the ink on the left: away from the pole, and up
THROWN = (0.06, 0.05, 2.0, 5.0)  # on the right: the same, degrees of freedom, limit
SPANS = (math.radians(19), math.radians(52))  # of the wire: at the far left, behind
SLACK = (0.3, 0.2)  # how far it hangs per unit of span, at the far left and behind
WHIP = 0.4  # how uneven the spans and slack are at the far left; none behind
SAG = 0.26  # the most it hangs, but for the spans that drag
DRAG = (0.2, 1.5, 2.0)  # the share that do, and how many times as long their wire is
ARMS = 7  # straight arms at each level
CONE = 0.55  # how far they reach on the page, at most, per unit below the pole's tip
SPREAD = (-55, 80)  # degrees they fan over on the page, from below level to above it
LIFT = 0.35  # how much an arm beside the pole rises per unit outward
FAN = 0.55  # how far a level is tipped toward the eye; at 0 it is seen edge-on
ROOTS = 4  # red lines that climb the pole on its left
HUG = 0.016  # how far apart they are beside it
SPARSE = 3  # one strand in this many shows its red line
PRUNED = (3, 1.0)  # long ropes cut on each side, of those ending above this, in cm
THINNED = (3, 0.65, 1.0)  # past the lights on the right above this last height, in cm:
# one line in this many runs on, for this share of its points
BLUER = 1.5  # how much heavier the blue ropes are on the left
TRIES = 200  # layouts to try for one key

Flat = Tuple[float, float]  # distance from the pole, height from the eye
Spot = Tuple[float, float, float]  # across, up, and off from the eye


@dataclass(frozen=True)
class Strand:
    tier: int
    size: float  # scale of both curves about the top
    angle: float  # direction it leaves the pole in
    drift: float  # how far it wanders around the pole on the way out
    rate: float  # how fast bias falls
    lift: float  # how high the rope's far anchor holds it
    rope: float  # complexity at the rope's far anchor
    rise: float  # slope of the branch at the pole
    droop: float  # how far it bends back down
    arm: float  # complexity at the end of the branch
    root: float  # where a branch leaves the floor
    points: int  # K: how many points it has to spend past its light

    def bias(self, x: float) -> float:
        return TOP * math.exp(-self.rate * x) + self.lift * (x / self.rope) ** 3

    def variance(self, x: float) -> float:
        return 0.4 + self.rise * x - self.droop * x * x

    def efficient(self) -> float:
        """Complexity where the two are equal."""
        low, high = 0.0, min(self.rope, self.arm)
        for _ in range(50):
            middle = (low + high) / 2
            if self.bias(middle) > self.variance(middle):
                low = middle
            else:
                high = middle
        return low

    def flat(self, x: float, error: float) -> Flat:
        return self.size * x, ABOVE - self.size * STEEPNESS * (TOP - error)

    def spot(self, flat: Flat) -> Spot:
        x, height = flat
        angle = self.angle + self.drift * x / self.size
        return x * math.sin(angle), height, AWAY - x * math.cos(angle)

    def light(self) -> Spot:
        x = self.efficient()
        return self.spot(self.flat(x, self.variance(x)))

    def rope_path(self) -> List[Spot]:
        xs = (self.rope * i / 40 for i in range(41))
        return [self.spot(self.flat(x, self.bias(x))) for x in xs]

    def bough(self, start: float, end: float) -> List[Spot]:
        xs = (start + (end - start) * i / 12 for i in range(13))
        return [self.spot(self.flat(x, self.variance(x))) for x in xs]

    def climb(self) -> List[Spot]:
        """Up from the floor through the pole and out to the light."""
        fork = self.flat(0.0, self.variance(0.0))[1]
        pole = [
            self.spot((self.root * (1 - t) ** 2, FLOOR + t * (fork - FLOOR)))
            for t in (0.0, 0.2, 0.4, 0.7)
        ]
        return pole + self.bough(0.0, self.efficient())

    def rest(self) -> List[Spot]:
        """On from the light to the end of the branch."""
        return self.bough(self.efficient(), self.arm)


def see(spot: Spot) -> Flat:
    """Where the eye sees a spot, in cm on the page."""
    across, up, off = spot
    off = max(off, NEAR)
    return ZOOM * across / off, ZOOM * up / off


def right(along: float, height: float, out: float = 0.0) -> Spot:
    """A spot on the right wall: along it from the corner, above the floor, and
    out into the room."""
    c, s = math.cos(TURN), math.sin(TURN)
    return (
        CORNER[0] + along * c - out * s,
        FLOOR + height,
        CORNER[1] - along * s - out * c,
    )


def left(along: float, height: float, out: float = 0.0) -> Spot:
    c, s = math.cos(TURN), math.sin(TURN)
    return (
        CORNER[0] - along * s + out * c,
        FLOOR + height,
        CORNER[1] - along * c - out * s,
    )


def room() -> Tuple[Dict[str, Spot], Dict[str, List[str]]]:
    """The corners of the room, and which of them an edge joins."""
    tall = CEILING - FLOOR
    hinge, latch, lintel = DOOR
    wide = latch - hinge
    along, out = hinge + wide * math.cos(AJAR), wide * math.sin(AJAR)
    near, far, top, deep = COUNTER
    corners = {
        "corner foot": right(0, 0),
        "corner head": right(0, tall),
        "right foot": right(9, 0),
        "right head": right(9, tall),
        "left foot": left(6, 0),
        "left head": left(6, tall),
        "hinge foot": right(hinge, 0),
        "hinge head": right(hinge, lintel),
        "latch foot": right(latch, 0),
        "latch head": right(latch, lintel),
        "door foot": right(along, 0, out),
        "door head": right(along, lintel, out),
        "counter foot": left(near, 0, deep),
        "counter end foot": left(far, 0, deep),
        "counter edge": left(near, top, deep),
        "counter end edge": left(far, top, deep),
        "counter back": left(near, top),
        "counter end back": left(far, top),
    }
    edges = [
        ("corner foot", "corner head"),
        ("corner foot", "hinge foot"),
        ("corner foot", "left foot"),
        ("corner head", "left head"),
        ("corner head", "right head"),
        ("latch foot", "right foot"),
        ("hinge foot", "hinge head"),
        ("hinge head", "latch head"),
        ("latch foot", "latch head"),
        ("hinge foot", "door foot"),
        ("hinge head", "door head"),
        ("door foot", "door head"),
        ("counter foot", "counter end foot"),
        ("counter foot", "counter edge"),
        ("counter end foot", "counter end edge"),
        ("counter edge", "counter end edge"),
        ("counter edge", "counter back"),
        ("counter end edge", "counter end back"),
        ("counter back", "counter end back"),
    ]
    joined: Dict[str, List[str]] = {name: [] for name in corners}
    for a, b in edges:
        joined[a].append(b)
        joined[b].append(a)
    return corners, joined


def ahead(tip: Spot, heading: Spot, draw: random.Random):
    """A place on the room's edges that a bough growing this way would meet, as an
    edge and a spot on it, or None if it grows toward the open side."""
    corners, joined = room()
    met = []
    # Things stand in the room. The bare lines of its floor and ceiling are only
    # reached by way of them.
    bare = {"left foot", "left head", "right foot", "right head"}
    for a in corners:
        for b in joined[a]:
            if bare & {a, b} or {a, b} == {"corner foot", "hinge foot"}:
                continue
            for i in range(1, 10):
                t = i / 10
                spot = tuple(p + (q - p) * t for p, q in zip(corners[a], corners[b]))
                way = [q - p for p, q in zip(tip, spot)]
                far = math.hypot(*way)
                straight = sum(v * h for v, h in zip(way, heading)) / far
                if straight > 0.35 and abs(way[1]) < 1.3 and spot[2] > 2 * NEAR:
                    met.append((far * (2 - straight) + 1.5 * abs(way[1]), a, b, spot))
    if not met:
        return None
    _, a, b, spot = draw.choice(sorted(met)[:14])
    return a, b, spot


def grow(path: List[Spot], draw: random.Random) -> List[Spot]:
    """On from the tip of a bough the way it was going, and where it meets an edge
    of the room, along that and the ones it leads to, none of them twice."""
    tip, before = path[-1], path[-4]
    out = (tip[0], 0.0, tip[2] - AWAY)
    size = math.hypot(*out)
    heading = tuple(v / size for v in out)
    last = [q - p for p, q in zip(before, tip)]
    size = math.hypot(*last)
    found = ahead(tip, heading, draw)
    corners, joined = room()
    if found:
        a, b, end = found
        here = draw.choice((a, b))
        along = [q - p for p, q in zip(end, corners[here])]
    else:
        # Nothing there to hold it, so it hangs.
        long = draw.uniform(0.4, 1.0)
        end = tuple(p + long * h for p, h in zip(tip, heading))
        end = (end[0], end[1] - draw.uniform(0.3, 0.9), end[2])
        along = (0.0, -1.0, 0.0)
    far = math.dist(tip, end)
    # It leaves along the bough and comes in along the edge it meets.
    first = tuple(p + v / size * 0.4 * far for p, v in zip(tip, last))
    reach = math.hypot(*along)
    second = tuple(
        q - v / reach * 0.3 * far + draw.gauss(0, 0.05) * far
        for q, v in zip(end, along)
    )
    air = []
    for i in range(1, 21):
        t = i / 20
        x, y, z = (
            (1 - t) ** 3 * p
            + 3 * (1 - t) ** 2 * t * q
            + 3 * (1 - t) * t * t * r
            + t**3 * e
            for p, q, r, e in zip(tip, first, second, end)
        )
        air.append((x, max(y, FLOOR), z))
    if not found:
        return air
    off = [draw.gauss(0, WOBBLE) for _ in range(3)]
    walked, crawl = {frozenset((a, b))}, []
    while True:
        crawl.append(tuple(v + o for v, o in zip(corners[here], off)))
        ways = [name for name in joined[here] if frozenset((here, name)) not in walked]
        if not ways:
            return air + crawl
        there = draw.choice(ways)
        walked.add(frozenset((here, there)))
        here = there


def spend(path: List[Spot], points: int) -> List[Spot]:
    """Equal steps along a path, until the points or the path run out."""
    spots, carry = [], 0.0
    for a, b in zip(path, path[1:]):
        length = math.dist(a, b)
        while carry <= length and length:
            if len(spots) >= points:
                return spots
            t = carry / length
            spots.append(tuple(p + (q - p) * t for p, q in zip(a, b)))
            carry += POINT
        carry -= length
    return spots


def lean(place: float) -> float:
    """The direction a strand grows in, from its place in an even round of them,
    0 to 1: the first :data:`FROZEN` of the round fills the right half."""
    place %= 1.0
    if place < FROZEN:
        return math.pi * place / FROZEN
    return math.pi * (1 + (place - FROZEN) / (1 - FROZEN))


def strands(seed: str) -> List[Strand]:
    draw = random.Random(seed)
    grown = []
    for tier in range(TIERS):
        turn = draw.random()
        for n in range(ROPES):
            size = min(SMALLEST * GROWTH ** (tier + draw.uniform(-0.4, 0.4)), LARGEST)
            while True:
                strand = Strand(
                    tier=tier,
                    size=size,
                    angle=lean(turn + (n + draw.uniform(-0.35, 0.35)) / ROPES),
                    drift=draw.uniform(-0.12, 0.12),
                    rate=draw.uniform(1.9, 2.6),
                    lift=draw.uniform(0.1, 1.0),
                    rope=draw.uniform(2.4, 3.6),
                    rise=draw.uniform(0.35, 0.75),
                    droop=draw.uniform(0.5, 0.75),
                    arm=draw.uniform(1.25, 1.6),
                    root=draw.uniform(-CLIMB, CLIMB),
                    points=round(abs(draw.gauss(0, REACH))),
                )
                # Every bough ends lower than it leaves the pole.
                most = 0.9 * strand.droop * strand.arm
                strand = replace(strand, rise=min(strand.rise, most))
                # Hung too high, a rope clears its branch and the pair has no light.
                if strand.efficient() < 0.85 * min(strand.rope, strand.arm):
                    break
            grown.append(strand)
    return grown


def spent(strand: Strand, draw: random.Random) -> List[Spot]:
    """The points a red line has past its light: the rest of its bough, and then
    as far as it can grow."""
    bough = strand.rest()
    return spend(bough + grow(bough, draw), strand.points)


def around(a: Spot, b: Spot) -> Tuple[float, float, float, float]:
    """The way from one spot to another around the pole: the angle and distance
    from it to start at, and how much each changes."""
    far, end = math.hypot(a[0], AWAY - a[2]), math.hypot(b[0], AWAY - b[2])
    turn = math.atan2(a[0], AWAY - a[2])
    swing = math.atan2(b[0], AWAY - b[2]) - turn
    swing = (swing + math.pi) % (2 * math.pi) - math.pi
    return turn, far, swing, end - far


def across(a: Spot, b: Spot) -> float:
    """How far apart two spots are around the pole, leaving out their heights."""
    _, far, swing, wide = around(a, b)
    return math.hypot((far + wide / 2) * swing, wide)


def hanging(a: Spot, b: Spot, slack: float) -> List[Spot]:
    """A slack length between two spots, lying around the pole."""
    turn, far, swing, wide = around(a, b)
    hang = min(slack * across(a, b), SAG)
    length = []
    for i in range(13):
        t = i / 12
        angle, out = turn + swing * t, far + wide * t
        up = a[1] + (b[1] - a[1]) * t - 4 * hang * t * (1 - t)
        length.append((out * math.sin(angle), up, AWAY - out * math.cos(angle)))
    return length


def garland(lights: List[Spot]) -> List[Spot]:
    """The lights a garland is strung between, top to bottom, going around the tree
    at an even pitch.

    The spiral that would be ideal has :data:`STEPS` places on each turn. At each the
    garland takes the light nearest in height, or goes on without one if there is
    none close. Of all the ways to start and to turn, the one that strays least is
    kept. Right of the pole, where lights are dense, it then takes in every other
    light it passes near.
    """
    heights = sorted((spot[1] for spot in lights), reverse=True)
    high, low = heights[2], heights[-3]
    pitch = (high - low) / TURNS
    angles = [math.atan2(x, AWAY - off) for x, _, off in lights]

    def ideal(turned):
        return high - pitch * turned / (2 * math.pi)

    best, least = None, math.inf
    for way in (-1, 1):
        for phase in range(24):
            start = 2 * math.pi * phase / 24
            chain, strayed, skipped = {}, 0.0, 0
            for step in range(TURNS * STEPS + 1):
                turned = 2 * math.pi * step / STEPS
                ways = []
                for spot, angle in zip(lights, angles):
                    off = way * (angle - start) - turned
                    off = (off + math.pi) % (2 * math.pi) - math.pi
                    if abs(off) <= math.pi / STEPS:
                        miss = abs(spot[1] - ideal(turned + off))
                        ways.append((miss, turned + off, spot))
                miss, at, spot = min(ways, default=(math.inf, 0.0, None))
                if miss < 0.5 * pitch:
                    chain[at] = spot
                    skipped = 0
                else:
                    skipped += 1
                strayed += (min(miss, pitch) * (1 + 2 * (skipped > 1))) ** 2
            if strayed < least:
                best, least = (way, start, chain), strayed
    way, start, chain = best
    for spot, angle in zip(lights, angles):
        if spot[0] <= 0 or spot in chain.values():
            continue
        first = way * (angle - start) % (2 * math.pi)
        at = min(
            (first + 2 * math.pi * n for n in range(TURNS)),
            key=lambda turned: abs(spot[1] - ideal(turned)),
        )
        if abs(spot[1] - ideal(at)) < 0.22 * pitch and all(
            abs(at - other) > 0.22 for other in chain
        ):
            chain[at] = spot
    return [chain[at] for at in sorted(chain)]


def wire(a: Spot, b: Spot, draw: random.Random) -> List[List[Spot]]:
    """The spans a wire hangs in between two lights left of the pole. Out at the far
    left they are short, deep and uneven; toward the pole, in front and behind, they
    lengthen into even ones."""
    turn, far, swing, wide = around(a, b)
    # How far out to the left each place is, and the spans used up on the way to it.
    outs = [abs(math.sin(turn + swing * i / 60)) for i in range(61)]
    used = [0.0]
    for out in outs[1:]:
        span = SPANS[1] + (SPANS[0] - SPANS[1]) * out
        used.append(used[-1] + abs(swing) / 60 / span)
    count = max(1, round(used[-1]))
    places = [0]
    for n in range(1, count):
        at = next(i for i, u in enumerate(used) if u >= used[-1] * n / count)
        uneven = WHIP * outs[at] ** 4 * draw.uniform(-1, 1)
        want = used[-1] * (n + uneven) / count
        places.append(next(i for i, u in enumerate(used) if u >= want))
    places.append(60)
    hooks = [a]
    for i in places[1:-1]:
        angle, out = turn + swing * i / 60, far + wide * i / 60
        up = a[1] + (b[1] - a[1]) * i / 60
        hooks.append((out * math.sin(angle), up, AWAY - out * math.cos(angle)))
    hooks.append(b)
    spans = []
    for c, d, i, j in zip(hooks, hooks[1:], places, places[1:]):
        out = outs[(i + j) // 2]
        slack = SLACK[1] + (SLACK[0] - SLACK[1]) * out
        slack *= 1 + WHIP * out**4 * draw.uniform(-1, 1)
        spans.append(hanging(c, d, slack))
    return spans


def length(path: List[Spot]) -> float:
    return sum(math.dist(a, b) for a, b in zip(path, path[1:]))


def drag(span: List[Spot], times: float) -> List[Spot]:
    """A span between the same two places with this many times as much wire in it,
    hanging as far as that lets it and lying on the floor if it gets there."""
    start, end = span[0][1], span[-1][1]

    def hung(deep: float) -> List[Spot]:
        wire = []
        for i, (x, up, off) in enumerate(span):
            taut = start + (end - start) * i / (len(span) - 1)
            wire.append((x, taut + (up - taut) * deep, off))
        return wire

    low, high = 1.0, 20.0
    for _ in range(30):
        deep = (low + high) / 2
        if length(hung(deep)) < times * length(span):
            low = deep
        else:
            high = deep
    return [(x, max(up, FLOOR + 0.02), off) for x, up, off in hung(deep)]


def strung(chain: List[Spot], draw: random.Random) -> Tuple[List[Spot], List[Spot]]:
    """The line the garland is drawn along, and the places it hangs from on the left.

    Left of the pole it is wire; right of it it is lightning, straight pieces that
    stray to one side and then the other."""
    stops, path, side = [chain[0]], [chain[0]], 1
    hooks: List[Spot] = []
    for a, b in zip(chain, chain[1:]):
        if a[0] * b[0] < 0:  # stop in line with the pole, where one becomes the other
            turn, far, swing, wide = around(a, b)
            half = math.pi * (round(turn / math.pi + 0.5 * math.copysign(1, swing)))
            t = (half - turn) / swing
            out = (far + wide * t) * math.cos(half)
            stops.append((0.0, a[1] + (b[1] - a[1]) * t, AWAY - out))
        stops.append(b)
    wires = {
        a: wire(a, b, draw) for a, b in zip(stops, stops[1:]) if min(a[0], b[0]) < 0
    }
    # Some of it is let down further: every other span, from the widest on the page.
    share, least, most = DRAG
    spans = [(a, i) for a, some in wires.items() for i in range(len(some))]
    spans.sort(
        key=lambda at: -math.dist(*(see(wires[at[0]][at[1]][e]) for e in (0, -1)))
    )
    for a, i in spans[: 2 * round(share * len(spans)) : 2]:
        wires[a][i] = drag(wires[a][i], draw.uniform(least, most))
    for a, b in zip(stops, stops[1:]):
        if a in wires:
            spans = wires[a]
            hooks += [span[0] for span in spans] + [b]
            path += [spot for span in spans for spot in span[1:]][:-1]
        else:
            pieces = max(1, round(math.dist(a, b) / KINK[0]))
            out = math.hypot((a[0] + b[0]) / 2, AWAY - (a[2] + b[2]) / 2)
            for i in range(1, pieces):
                t = (i + draw.uniform(-0.25, 0.25)) / pieces
                stray = KINK[1] * min(1.0, out / 0.5)
                x, up, off = (v + (w - v) * t for v, w in zip(a, b))
                path.append(
                    (
                        max(x + draw.gauss(0, stray / 2), 0.0),
                        up + side * stray * draw.uniform(0.5, 1.5),
                        off + draw.gauss(0, stray / 2),
                    )
                )
                side = -side
        path.append(b)
    return path, hooks


def ink(path: List[Spot], draw: random.Random) -> List[Tuple[Spot, float]]:
    """Drops along the garland as it is drawn, as (spot, size).

    Left of the pole they are normal about the droop, and keep close to it. Right of
    it they follow Student's t, so most crowd the lightning and a few are thrown far.
    They are one size everywhere, so only distance from the eye makes them look
    different. No two overlap.
    """
    pieces = list(zip(path, path[1:]))
    long = [math.dist(a, b) for a, b in pieces]
    drops: List[Tuple[Spot, float]] = []
    placed: List[Tuple[Flat, float]] = []
    for _ in range(20 * INK):
        (a, b), t = draw.choices(pieces, long)[0], draw.random()
        x, up, off = (v + (w - v) * t for v, w in zip(a, b))
        out = math.hypot(x, AWAY - off)
        if out < 0.01:
            continue
        is_right = a[0] + b[0] > 0
        wide, tall = BAND
        if is_right:
            wide, tall, freedom, limit = THROWN
            tail = min(
                limit, 1 / math.sqrt(draw.gammavariate(freedom / 2, 2 / freedom))
            )
            wide, tall = wide * tail, tall * tail
        # At the crown the loops are smaller than the band.
        fit = min(1.0, out / 0.3)
        thrown = 1 + draw.gauss(0, wide) * fit / out
        spot = (
            x * thrown,
            up + draw.gauss(0, tall) * fit,
            AWAY - (AWAY - off) * thrown,
        )
        # A drop stays on the side it was drawn for.
        if spot[1] <= FLOOR or spot[2] <= NEAR or (spot[0] > 0) != is_right:
            continue
        size = PLANET * draw.uniform(0.8, 1.2) * (0.5 + 0.5 * fit) * AWAY / spot[2]
        at = see(spot)
        # A point is 0.035 cm, and a drop's size is its width.
        if all(math.dist(at, o) > 0.01 + 0.0175 * (size + w) for o, w in placed):
            drops.append((spot, size))
            placed.append((at, size))
            if len(drops) == INK:
                break
    return drops


def sides(path: List[Spot]) -> List[Tuple[bool, List[Spot]]]:
    """A path cut where it passes the pole, each piece with whether it is right."""
    pieces: List[Tuple[bool, List[Spot]]] = []
    side, piece = None, []
    for spot in path:
        here = None if abs(spot[0]) < 1e-9 else spot[0] > 0
        if side is not None and here is not None and here != side:
            a = piece[-1]
            t = a[0] / (a[0] - spot[0])
            pole = tuple(v + (w - v) * t for v, w in zip(a, spot))
            pieces.append((side, piece + [pole]))
            piece = [pole]
        side = side if here is None else here
        piece.append(spot)
    return pieces + [(bool(side), piece)]


def touched(spots: List[Spot]) -> int:
    """How many of these spots lie on an edge of the room."""
    corners, joined = room()
    edges = [(corners[a], corners[b]) for a in joined for b in joined[a] if a < b]
    return sum(
        any(
            math.dist(a, spot) + math.dist(spot, b) - math.dist(a, b) < 0.02
            for a, b in edges
        )
        for spot in spots
    )


@dataclass(frozen=True)
class Layout:
    strands: List[Strand]
    spent: List[List[Spot]]  # the points each strand has past its light
    chain: List[Spot]  # the lights the garland is strung between
    path: List[Spot]  # the line it is drawn along
    hooks: List[Spot]  # the places on the left it hangs from
    drops: List[Tuple[Spot, float]]


def layout(key: str) -> Layout:
    """The tree a key grows. Layouts are drawn one after another from the key until
    one hints at the room without drawing it and has ropes that pass the eye."""
    for n in range(TRIES):
        seed = f"{key}/{n}"
        grown, draw = strands(seed), random.Random(f"{seed}/lines")
        passing = sum(any(p[2] < NEAR for p in s.rope_path()) for s in grown)
        if not 1 <= passing <= 3:
            continue
        lines = [spent(strand, draw) for strand in grown]
        along = [touched(line) for line in lines]
        if 2 <= sum(n > 35 for n in along) <= 5 and sum(n > 4 for n in along) <= 14:
            break
    draw = random.Random(f"{seed}/garland")
    lights = [strand.light() for strand in grown]
    chain = garland(lights)
    path, hooks = strung(chain, draw)
    return Layout(grown, lines, chain, path, hooks, ink(path, draw))


def bulbs(grown: Layout) -> List[Tuple[Spot, float]]:
    """The red bulbs left of the pole, as (spot, size). Each takes the place of a drop of
    ink, so they lie as the ink does: one in each of an even split of it by height, and
    of a few places there, the one furthest from the bulbs above."""
    draw = random.Random(repr(grown.drops[0]))
    count, wide = BULBS
    ink = [
        spot for spot, _ in grown.drops if see(spot)[0] < -0.035 * wide and spot[2] > 1
    ]
    ink.sort(key=lambda spot: -see(spot)[1])
    hung: List[Spot] = []
    for n in range(count):
        band = ink[n * len(ink) // count : (n + 1) * len(ink) // count]
        hung.append(
            max(
                draw.sample(band, min(12, len(band))),
                key=lambda spot: min(
                    (math.dist(see(spot), see(other)) for other in hung), default=0.0
                ),
            )
        )
    return [(spot, wide * AWAY / spot[2]) for spot in hung]


def arms(grown: Layout) -> List[Tuple[int, Spot, Spot]]:
    """The straight arms right of the pole, as (tier, fork, tip).

    A level leaves the pole at one height and goes around its right half, at even
    angles as they are seen. Most levels are near the height of the eye, where a flat
    round would be seen edge-on with every arm on one line, so each is tipped toward
    the eye until it opens into the same fan. Together they keep inside a cone, so they
    shorten toward the top and come to a point there."""
    draw = random.Random(repr(grown.strands[0]))
    held: List[Tuple[int, Spot, Spot]] = []
    peak = see((0.0, POLE[1], AWAY))[1]
    for tier in range(TIERS):
        sizes = [strand.size for strand in grown.strands if strand.tier == tier]
        size = sum(sizes) / len(sizes)
        level = ABOVE - size * STEEPNESS * (TOP - 0.5)  # where a branch leaves it
        fork = (0.0, level, AWAY)

        def tip(turn: float, out: float) -> Spot:
            rise = LIFT - (FAN + level / AWAY) * math.cos(turn)
            return out * math.sin(turn), level + rise * out, AWAY - out * math.cos(turn)

        def seen(turn: float) -> float:
            """The angle on the page an arm leaves the pole at, in degrees."""
            (x, foot), (far, head) = see(fork), see(tip(turn, 1.0))
            return math.degrees(math.atan2(head - foot, far - x))

        step = (SPREAD[1] - SPREAD[0]) / ARMS
        for n in range(ARMS):
            want = SPREAD[0] + step * (n + 0.5 + draw.uniform(-0.15, 0.15))
            front, back = 0.0, math.pi
            for _ in range(30):
                turn = (front + back) / 2
                if seen(turn) < want:
                    front = turn
                else:
                    back = turn
            # Cut where it would leave the cone that comes to a point at the pole's tip.
            out, slope = size * draw.uniform(1.25, 1.6), CONE * draw.uniform(0.85, 1)
            short, long = 0.0, out
            for _ in range(30):
                far, high = see(tip(turn, out))
                if far <= slope * (peak - high):
                    short = out
                else:
                    long = out
                out = (short + long) / 2
            held.append((tier, fork, tip(turn, out)))
    return held


def roots(grown: Layout) -> List[List[Spot]]:
    """The red lines that climb the pole on its left, the whole way from the floor to
    its tip: a small fan at the foot, then close beside the core, side by side, closing on it at the top.
    """
    draw = random.Random(repr(grown.strands[-1]))
    lines = []
    for n in range(ROOTS):
        foot = CLIMB * (n + 0.6 + draw.uniform(-0.2, 0.2)) / ROOTS
        beside = HUG * (n + 1.5)
        path = []
        for i in range(25):
            t = i / 24
            out = beside * (1 - t**6) + max(foot - beside, 0.0) * (1 - t) ** 4
            path.append((-out, FLOOR + t * (POLE[1] - FLOOR), AWAY))
        lines.append(path)
    return lines


def reddened(grown: Layout) -> List[bool]:
    """Which strands show their red rope: an even share of every tier."""
    return [
        i % ROPES % SPARSE == strand.tier % SPARSE
        for i, strand in enumerate(grown.strands)
    ]


def pruned(grown: Layout) -> List[int]:
    """The strands whose rope is cut: on each side, of the ropes that show and end near
    the top, the ones that reach furthest from the pole."""
    count, height = PRUNED
    shown = reddened(grown)
    ends = [strand.rope_path()[-1] for strand in grown.strands]
    cut: List[int] = []
    for is_right in (False, True):
        reach = [
            (abs(see(end)[0]), i)
            for i, end in enumerate(ends)
            if (end[0] > 0) == is_right
            and (shown[i] or not is_right)
            and end[2] > NEAR
            and see(end)[1] > height
        ]
        cut += [i for _, i in sorted(reach)[-count:]]
    return cut


def thinned(grown: Layout) -> List[List[Spot]]:
    """The points each strand shows past its light. Near the top on the right they
    would crowd together, so only one in a few runs on, and it stops early. They are
    ranked by how far they reach on the page, so long and short ones thin alike."""
    every, share, height = THINNED
    shown = list(grown.spent)
    reach = []
    for i, (strand, spots) in enumerate(zip(grown.strands, grown.spent)):
        light = strand.light()
        if light[0] > 0 and light[2] > NEAR and see(light)[1] > height:
            far = max((see(spot)[0] for spot in spots if spot[2] > NEAR), default=0.0)
            reach.append((far, i))
    for n, (_, i) in enumerate(sorted(reach, reverse=True)):
        kept = n % every == every - 1
        shown[i] = shown[i][: round(share * len(shown[i]))] if kept else []
    return shown


def anchored(path: List[Spot]) -> List[Spot]:
    """A red rope as far as the first line of the door or its frame that it meets on the
    page, where it is tied off; all of it if it meets none."""
    corners, _ = room()
    edges = [
        (see(corners[a]), see(corners[b]))
        for names in SKETCH[:2]
        for a, b in zip(names, names[1:])
    ]
    for i, (a, b) in enumerate(zip(path, path[1:])):
        if min(a[2], b[2]) <= NEAR:
            break
        (x, y), (far, high) = see(a), see(b)
        met = []
        for (left, low), (end, top) in edges:
            across = (far - x) * (top - low) - (high - y) * (end - left)
            if not across:
                continue
            t = ((left - x) * (top - low) - (low - y) * (end - left)) / across
            along = ((left - x) * (high - y) - (low - y) * (far - x)) / across
            if 0 <= t <= 1 and 0 <= along <= 1:
                met.append(t)
        if met:
            # The same place in the room, where the nearer half of a step looks longer.
            t = min(met) * a[2] / (min(met) * a[2] + (1 - min(met)) * b[2])
            return path[: i + 1] + [tuple(v + (w - v) * t for v, w in zip(a, b))]
    return path


def drawing(key: str) -> str:
    half, bottom, top = FRAME
    grown = layout(key)
    marks: List[Tuple[float, str]] = []

    def line(path: List[Spot], style: str, width: float, colors):
        seen = []
        for spot in path:
            if spot[2] < NEAR:
                break
            seen.append(spot)
        for is_right, piece in sides(seen):
            if colors[is_right] is None:
                continue
            points = " -- ".join("({:.2f},{:.2f})".format(*see(s)) for s in piece)
            marks.append(
                (
                    min(spot[2] for spot in piece),
                    f"\\draw[{colors[is_right]}, {style}, line width={width:.2f}pt]"
                    f" {points};",
                )
            )

    def dots(spots: List[Spot], size: float, colors) -> None:
        # Runs of points together, each run in front of what is behind it.
        for i in range(0, len(spots), 10):
            near = [spot for spot in spots[i : i + 10] if spot[2] > NEAR]
            for is_right, color in enumerate(colors):
                run = [spot for spot in near if color and (spot[0] > 0) == is_right]
                if not run:
                    continue
                # A line of no length under a round cap is a dot.
                seen = " ".join(
                    "({0:.2f},{1:.2f}) -- ({0:.2f},{1:.2f})".format(*see(spot))
                    for spot in run
                )
                off = sum(spot[2] for spot in run) / len(run)
                marks.append(
                    (
                        off,
                        f"\\draw[{color}!75, line cap=round, line width={size * AWAY / off:.2f}pt] {seen};",
                    )
                )

    def piecewise(path: List[Spot], widths: Flat, colors) -> None:
        # A dashed line in short pieces, each at its own depth, the dashes unbroken.
        for is_right, side in sides([spot for spot in path if spot[2] > NEAR]):
            if colors[is_right] is None:
                continue
            gone, width = 0.0, widths[is_right]
            for i in range(0, len(side) - 1, 4):
                piece = side[i : i + 5]
                seen = [see(spot) for spot in piece]
                points = " -- ".join("({:.2f},{:.2f})".format(*at) for at in seen)
                marks.append(
                    (
                        sum(spot[2] for spot in piece) / len(piece),
                        f"\\draw[{colors[is_right]}, dash pattern=on 3pt off 2pt, dash"
                        f" phase={gone % 5:.2f}pt, line width={width:.2f}pt] {points};",
                    )
                )
                gone += 28.45 * sum(math.dist(a, b) for a, b in zip(seen, seen[1:]))

    for a, b in zip(grown.path, grown.path[1:]):
        parts = math.ceil(math.dist(a, b) / 0.15)
        for i in range(parts):
            ends = [
                tuple(v + (w - v) * t / parts for v, w in zip(a, b)) for t in (i, i + 1)
            ]
            off = (ends[0][2] + ends[1][2]) / 2
            depth = off if off > AWAY else min(off, AWAY - CLIMB - 0.04)
            width = HEAVY * (AWAY / off) ** 1.5
            if ends[0][0] + ends[1][0] > 0:
                width *= 0.8
            points = " -- ".join("({:.2f},{:.2f})".format(*see(s)) for s in ends)
            # A white edge parts it from whatever it passes in front of.
            marks.append(
                (
                    depth + 0.02,
                    f"\\draw[white, line width={width + 1.2:.2f}pt] {points};",
                )
            )
            marks.append(
                (
                    depth,
                    f"\\draw[black, line cap=round, line width={width:.2f}pt] {points};",
                )
            )
    # The core covers the lines that climb the pole, and the garland covers the core
    # wherever it passes in front.
    (x, foot), (_, head) = (see((0.0, up, AWAY)) for up in POLE)
    marks.append(
        (
            AWAY - CLIMB,
            f"\\draw[black, line cap=round, line width={CORE:.2f}pt]"
            f" ({x:.2f},{foot:.2f}) -- ({x:.2f},{head:.2f});",
        )
    )
    lit = bulbs(grown)
    for spot, size in lit:
        x, y = see(spot)
        marks.append(
            (
                min(spot[2], AWAY - CLIMB) - 0.1,
                f"\\filldraw[fill=red!85, draw=white, line width=0.6pt]"
                f" ({x:.2f},{y:.2f}) circle ({size / 2:.2f}pt);",
            )
        )
    for spot, size in grown.drops:
        x, y = see(spot)
        if any(math.dist((x, y), see(at)) < 0.0175 * (size + w) for at, w in lit):
            continue  # behind a bulb
        marks.append(
            (spot[2], f"\\fill[black] ({x:.2f},{y:.2f}) circle ({size / 2:.2f}pt);")
        )

    cut = pruned(grown)
    lines = zip(grown.strands, thinned(grown), reddened(grown))
    for i, (strand, spots, red) in enumerate(lines):
        width = 0.25 + 0.06 * strand.tier
        # Nearer is heavier and darker, so a branch shows which way it points.
        near = AWAY / max(strand.light()[2], NEAR)
        shade = min(max(round(70 * near**1.5), 35), 90)
        path = strand.climb()
        line(
            path[:5],
            "densely dotted",
            1.5 * width,
            (None, "blue!75"),
        )
        line(
            path[4:],
            "densely dotted",
            1.5 * width * near,
            (None, f"blue!{shade}"),
        )
        dots(spots, 0.85, (None, "blue"))
        if i not in cut:
            rope = strand.rope_path()
            piecewise(
                anchored(rope) if red and rope[-1][0] > 0 else rope,
                (BLUER * width, width),
                ("blue!75", "red!75" if red else None),
            )
        light = strand.light()
        if light[2] > NEAR:
            x, y = see(light)
            marks.append(
                (
                    light[2] - 0.05,
                    f"\\fill[black] ({x:.2f},{y:.2f}) circle ({0.3 + 0.17 * strand.tier:.2f}pt);",
                )
            )
    for path in roots(grown):
        line(path, "densely dotted", 0.7, ("red!75", None))
    for tier, fork, tip in arms(grown):
        # In pieces, each at its own depth, heavier and darker the nearer it is.
        for i in range(6):
            ends = [
                tuple(a + (b - a) * t / 6 for a, b in zip(fork, tip))
                for t in (i, i + 1)
            ]
            off = (ends[0][2] + ends[1][2]) / 2
            if ends[1][2] < NEAR:
                break
            near = AWAY / off
            shade = min(max(round(65 * near), 35), 80)
            line(
                ends,
                "densely dotted",
                1.25 * (0.25 + 0.06 * tier) * near,
                (None, f"red!{shade}"),
            )
    corners, _ = room()
    for names in SKETCH:
        dots(spend([corners[name] for name in names], 10_000), 1.1, ("red", "red"))
    # The far side first, so nearer lines are drawn over it.
    body = [mark for _, mark in sorted(marks, key=lambda m: -m[0])]
    return "\n".join(
        ["\\begin{tikzpicture}", f"\\clip ({-half},{bottom}) rectangle ({half},{top});"]
        + body
        + ["\\end{tikzpicture}"]
    )


def newest_run() -> str:
    """The hash of the run the paper is about, or nothing before the first one."""
    runs = runs_newest_first()
    return runs[0][1] if runs else ""


def export_tree(run: Optional[str] = None) -> Dict:
    """Write research/tree.tex for a run's hash, the newest run's by default.
    Returns what was drawn."""
    run = run or newest_run()
    source = f" Grown from the hash of run \\texttt{{{run}}}." if run else ""
    with open(OUT_TEX, "w") as fh:
        fh.write("% Generated by praxis/pillars/tree.py - do not edit by hand.\n")
        fh.write("\\newcommand{\\paperTree}{%\n" + drawing(run) + "}\n")
        fh.write("\\newcommand{\\paperTreeRun}{" + source + "}\n")
    return {"strands": TIERS * ROPES, "run": run}
