"""The tree figure draws what its caption says."""

import functools
import math
import random
import re

import pytest

from praxis.pillars import tree
from praxis.pillars.build import OUTPUTS, STEPS
from praxis.pillars.thread import resolve_thread

KEY = "8fa845a5e"
layout = functools.lru_cache(tree.layout)  # a second each, and never changed here


def test_every_light_hangs_where_its_own_pair_crosses():
    for strand in layout(KEY).strands:
        x = strand.efficient()
        assert strand.bias(x) == pytest.approx(strand.variance(x))
        assert x < min(strand.rope, strand.arm)


def test_ropes_start_at_the_top_and_some_pass_the_eye():
    paths = [strand.rope_path() for strand in layout(KEY).strands]
    assert all(path[0] == pytest.approx((0.0, tree.ABOVE, tree.AWAY)) for path in paths)
    assert any(spot[2] < tree.NEAR for path in paths for spot in path)


def test_branches_come_up_from_the_floor_through_the_pole_to_their_light():
    for strand in layout(KEY).strands:
        path = strand.climb()
        assert path[0][1] == tree.FLOOR
        assert path[4][::2] == pytest.approx((0.0, tree.AWAY))  # on the pole
        assert path[-1] == pytest.approx(strand.light())


def test_boughs_droop_and_widen_toward_the_floor():
    def width(strand):
        return strand.size * strand.arm

    grown = layout(KEY).strands
    for strand in grown:
        tip, fork = strand.rest()[-1], strand.climb()[4]
        assert tip[1] < fork[1]  # it ends lower than it left the pole
    half = [s for s in grown if s.tier == tree.TIERS // 2]
    last = [s for s in grown if s.tier == tree.TIERS - 1]
    assert 2 < sum(map(width, last)) / sum(map(width, half)) < 3


def test_a_point_covers_the_same_distance_everywhere():
    spots = tree.spend([(0, 0, 0), (1, 0, 0), (1, 1, 0)], 10_000)
    along = [x + y for x, y, _ in spots]
    steps = [b - a for a, b in zip(along, along[1:])]
    assert steps == pytest.approx([tree.POINT] * len(steps))
    assert len(tree.spend([(0, 0, 0), (9, 0, 0)], 7)) == 7


def test_a_line_grows_on_from_its_light_without_a_break():
    grown = layout(KEY)
    for strand, spots in zip(grown.strands, grown.spent):
        assert len(spots) <= strand.points
        if spots:
            assert spots[0] == pytest.approx(strand.light())
        for a, b in zip(spots, spots[1:]):
            assert math.dist(a, b) <= tree.POINT + 1e-9


@pytest.mark.parametrize("key", ["", "8fa845a5e", "39ce905a0", "c0259d078"])
def test_any_run_grows_a_tree_that_hints_at_the_room(key):
    along = [tree.touched(spots) for spots in layout(key).spent]
    assert 2 <= sum(points > 35 for points in along) <= 5
    assert sum(points > 4 for points in along) < len(along) / 5


def test_a_run_has_one_tree_and_another_run_has_another():
    assert tree.drawing(KEY) == tree.drawing(KEY)
    assert tree.drawing(KEY) != tree.drawing("39ce905a0")


def test_the_garland_goes_all_the_way_around_from_light_to_light():
    for key in (KEY, "39ce905a0", "c0259d078"):
        grown = layout(key)
        chain = grown.chain
        assert set(chain) <= {strand.light() for strand in grown.strands}
        swings = [tree.around(a, b)[2] for a, b in zip(chain, chain[1:])]
        assert len({swing > 0 for swing in swings}) == 1  # never doubles back
        assert abs(sum(swings)) > 2 * math.pi * (tree.TURNS - 1)
        sides = {(x > 0, off > tree.AWAY) for x, _, off in chain}
        assert len(sides) == 4  # left and right, in front and behind


def test_the_garland_is_wire_on_the_left_and_lightning_on_the_right():
    grown = layout(KEY)
    path, held = grown.path, set(grown.chain) | set(grown.hooks)
    assert [spot for spot in path if spot in grown.chain] == grown.chain
    assert min(up for _, up, _ in path) > tree.FLOOR

    def bends(is_right):
        # Whether the line turns up at each place it is not held, along one side.
        signs = []
        for a, b, c in zip(path, path[1:], path[2:]):
            if b not in held and all((s[0] > 0) == is_right for s in (a, b, c)):
                t = math.dist(a, b) / (math.dist(a, b) + math.dist(b, c))
                signs.append(b[1] < a[1] + (c[1] - a[1]) * t)
        return signs

    left, right = bends(False), bends(True)
    assert sum(left) > 0.95 * len(left)  # always sagging
    assert 0.3 * len(right) < sum(right) < 0.7 * len(right)  # back and forth


def test_spans_of_wire_are_short_at_the_far_left_and_long_and_even_behind():
    draw = random.Random(0)

    def at(angle):
        angle = math.radians(angle)
        return (math.sin(angle), 0.0, tree.AWAY - math.cos(angle))

    def spans(start, end):
        return [
            (math.dist(span[0], span[-1]), -min(up for _, up, _ in span))
            for _ in range(20)
            for span in tree.wire(at(start), at(end), draw)
        ]

    side, behind = spans(-60, -120), spans(-120, -179)
    wide, long = ([width for width, _ in some] for some in (side, behind))
    assert sum(long) / len(long) > 1.3 * sum(wide) / len(wide)

    def uneven(some):
        mean = sum(some) / len(some)
        return math.sqrt(sum((v - mean) ** 2 for v in some) / len(some)) / mean

    assert uneven([sag for _, sag in side]) > 1.5 * uneven([sag for _, sag in behind])


def test_the_garland_comes_down_at_an_even_pitch():
    chain = layout(KEY).chain
    turned = [0.0]
    for a, b in zip(chain, chain[1:]):
        turned.append(turned[-1] + abs(tree.around(a, b)[2]) / (2 * math.pi))
    pitch = (chain[0][1] - chain[-1][1]) / turned[-1]
    strayed = [abs(chain[0][1] - t * pitch - spot[1]) for t, spot in zip(turned, chain)]
    assert max(strayed) < pitch


def stray(grown, is_right):
    """How far each drop on one side is from the garland, sorted."""
    fine = [
        tuple(v + (w - v) * t / 8 for v, w in zip(a, b))
        for a, b in zip(grown.path, grown.path[1:])
        for t in range(9)
    ]
    return sorted(
        min(math.dist(spot, at) for at in fine)
        for spot, _ in grown.drops
        if (spot[0] > 0) == is_right
    )


def test_ink_is_a_different_distribution_on_each_side():
    for key in (KEY, "39ce905a0"):
        left, right = (stray(layout(key), is_right) for is_right in (False, True))
        assert min(len(left), len(right)) > 0.2 * tree.INK
        assert left[-1] < 0.3  # strict: nothing far from the droop
        assert right[-1] > 1.3 * left[-1]

        def tail(apart):
            return apart[int(0.98 * len(apart))] / apart[len(apart) // 2]

        assert tail(right) > 1.2 * tail(left)


def test_ink_is_one_scale_on_every_side():
    grown = layout(KEY)
    assert len(grown.drops) > 0.8 * tree.INK
    real = {side: [] for side in ("left", "right", "near", "far")}
    for spot, size in grown.drops:
        if math.hypot(spot[0], tree.AWAY - spot[2]) < 0.4:
            continue  # the crown is drawn finer
        width = size * spot[2] / tree.AWAY  # as it is in the room
        real["right" if spot[0] > 0 else "left"].append(width)
        real["far" if spot[2] > tree.AWAY else "near"].append(width)
    means = [sum(widths) / len(widths) for widths in real.values()]
    assert max(means) < 1.1 * min(means)
    seen = [(tree.see(spot), size) for spot, size in grown.drops]
    for i, (a, wide) in enumerate(seen):
        for b, other in seen[:i]:
            assert math.dist(a, b) > 0.0175 * (wide + other)


def test_a_black_core_runs_down_the_pole_under_the_front_of_the_garland():
    marks = tree.drawing(KEY).split("\n")
    foot, head = (tree.see((0.0, up, tree.AWAY))[1] for up in tree.POLE)
    (core,) = [
        i for i, m in enumerate(marks) if f"(0.00,{foot:.2f}) -- (0.00,{head:.2f})" in m
    ]
    assert tree.FLOOR < tree.POLE[0] and tree.POLE[1] < tree.ABOVE  # it ends
    garland = [i for i, mark in enumerate(marks) if mark.startswith("\\draw[white")]
    assert min(garland) < core < max(garland)  # some behind it, some in front


def test_the_colors_trade_places_at_the_pole():
    path = [(-1.0, 0.0, 4.0), (1.0, 1.0, 4.0)]
    (left, a), (right, b) = tree.sides(path)
    assert (left, right) == (False, True)
    assert a[-1] == b[0] == pytest.approx((0.0, 0.5, 4.0))
    marks = re.findall(
        r"\\draw\[(red|blue)!\d+, (densely \w+).*?\] \((-?[\d.]+),.*\((-?[\d.]+),",
        tree.drawing(KEY),
    )
    worn = {"dashed": ("blue", "red"), "dotted": ("red", "blue")}  # left, right
    assert len(marks) > 100
    for color, style, first, last in marks:
        across = float(first) + float(last)
        if abs(across) > 0.02:
            assert color == worn[style.split()[1]][across > 0]


def test_blue_carries_the_tree_and_red_is_sparse():
    for key in (KEY, "39ce905a0", "c0259d078"):
        grown = layout(key)
        shown = tree.reddened(grown)
        assert 0.25 < sum(shown) / len(shown) < 0.45
        for tier in range(tree.TIERS):  # spread over the whole height
            assert any(s.tier == tier and r for s, r in zip(grown.strands, shown))
        for strand, spots, red in zip(grown.strands, grown.spent, shown):
            if strand.light()[0] < 0 and tree.touched(spots) > 35:
                assert red  # the outliers that draw the room stay
        marks = re.findall(
            r"\\draw\[(red|blue)!\d+, .*?line width=([\d.]+)pt\] \((-?[\d.]+),",
            tree.drawing(key),
        )
        for side in (False, True):
            inked = {"red": 0.0, "blue": 0.0}
            for color, width, across in marks:
                if (float(across) > 0) == side:
                    inked[color] += float(width)
            assert inked["blue"] > (1.5, 1.0)[side] * inked["red"]


def test_most_lights_are_on_the_taut_side():
    lights = [strand.light() for strand in layout(KEY).strands]
    taut = sum(across >= 0 for across, _, _ in lights)
    assert taut > 2.5 * (len(lights) - taut)
    assert len(lights) - taut >= tree.TIERS  # the slack side is sparse, not bare


def test_the_room_stands_square_and_the_door_fits_its_frame():
    corners, joined = tree.room()
    foot, hinge = corners["corner foot"], corners["hinge foot"]
    across = [b - a for a, b in zip(foot, hinge)]
    along = [b - a for a, b in zip(foot, corners["left foot"])]
    assert sum(a * b for a, b in zip(across, along)) == pytest.approx(0)
    assert math.dist(hinge, corners["door foot"]) == pytest.approx(
        math.dist(hinge, corners["latch foot"])
    )
    assert all(a in joined[b] for a in joined for b in joined[a])


def test_the_step_writes_the_same_tree_every_time(tmp_path, monkeypatch):
    out = tmp_path / "tree.tex"
    monkeypatch.setattr(tree, "OUT_TEX", str(out))
    tree.export_tree(KEY)
    text = out.read_text()
    tree.export_tree(KEY)
    assert out.read_text() == text
    assert text.count("\\newcommand{\\paperTree}") == 1
    assert f"\\texttt{{{KEY}}}" in text
    # TeX cannot hold a coordinate past about 575 cm.
    assert max(abs(float(n)) for n in re.findall(r"-?\d+\.\d+", text)) < 500
    assert "tree" in STEPS and "tree" in OUTPUTS
    assert "tree" in resolve_thread("acceptance").pillars
