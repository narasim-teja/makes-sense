"""How the worlds' animals move (tiles.gait) and what they look like moving (tiles.skins)."""

from itertools import pairwise

import numpy as np
import pytest

from tiles import atlas, gait, skins
from tiles import ecosystem as eco

SKINS = {
    "hare": (0, skins.HARE_SKIN), "deer": (1, skins.DEER_SKIN), "oryx": (1, skins.ORYX_SKIN), "fox": (2, skins.FOX_SKIN),
    "crab": (0, skins.CRAB_SKIN), "seal": (1, skins.SEAL_SKIN),
}  # fmt: skip


def beast(x, who=1, mode=eco.GRAZE, left=False, sated=False, new=False, alive=True):
    """x in art px."""
    return gait.Beast(alive, who, round(x * gait.U), left, sated, new, mode, False)


def goes(skin, who, moves, x=200.0, k=0):
    """The Walkers of slot k as its state makes these moves (art px a step, mode)."""
    four = (skin,) * 4
    w = [gait.Walker()] * k + [gait.begin(k, beast(x, who), skin)]
    out = [w[k]]
    dead = [beast(0, alive=False)] * k
    for d, mode in moves:
        x += d
        w = gait.step(w, [*dead, beast(x, who, mode, d < 0)], four)
        out.append(w[k])
    return out


ROAM = [(0.8, eco.GRAZE)] * 60
FLY = [(4.2, eco.FLEE)] * 30
ABOUT = [
    *ROAM,
    *FLY,
    *[(0.1, eco.GRAZE)] * 12,
    *[(-1.1, eco.GRAZE)] * 60,
    *[(-5.6, eco.FLEE)] * 30,
    *[(0, eco.REST)] * 12,
]


def test_every_pose_is_a_box_of_two_bits_a_pixel():
    for name, rows in skins.POSES.items():
        assert len({len(r) for r in rows}) == 1 and len(rows[0]) <= 32, name
        assert set("".join(rows)) <= set(".xow"), name


@pytest.mark.parametrize("name", SKINS)
@pytest.mark.parametrize("gait_of", ["walk", "run", "stalk"])
def test_a_foot_that_stands_is_drawn_and_goes_back_as_the_body_goes_on(name, gait_of):
    frames = getattr(SKINS[name][1], gait_of)
    for f, g in enumerate(frames):
        rows = skins.POSES[g.pose]
        for _foot, x in g.stands:
            assert g.lift == 0 and rows[-1][x] != ".", (g.pose, x)
        after = dict(frames[(f + 1) % len(frames)].stands)
        for foot, x in g.stands:
            assert foot not in after or after[foot] in (x - skins.FRAME_PX, max(after.values())), (
                g.pose
            )


@pytest.mark.parametrize("name", SKINS)
@pytest.mark.parametrize("k", [0, 3, 7])
def test_a_planted_foot_stays_within_a_pixel(name, k):
    """At 14 frames a second and 4 steps, over walks, flights, turns and stops, a foot stands where it was put down."""
    who, skin = SKINS[name]
    worst, stands = slides(goes(skin, who, ABOUT, k=k), skin, k)
    assert stands > 20 and worst <= 1


@pytest.mark.parametrize("name", SKINS)
@pytest.mark.parametrize("seed", range(6))
def test_a_planted_foot_stays_through_any_change_of_pace(name, seed):
    who, skin = SKINS[name]
    rng = np.random.default_rng(seed)
    moves = []
    for _ in range(40):
        fast = rng.random() < 0.5
        d = rng.uniform(2, 6.5) if fast else rng.uniform(0, 1.8)
        mode = (eco.HUNT if who == eco.HUNTER else eco.FLEE) if fast else eco.GRAZE
        moves += [(d * rng.choice([-1, 1], p=[0.3, 0.7]), mode)] * int(rng.integers(2, 14))
    worst, stands = slides(goes(skin, who, moves), skin, 0)
    assert stands > 100 and worst <= 1


def slides(cast, skin, k):
    """The most px a foot moves across the screen while it stands, over the frames of these steps; and how often one stood on."""
    put, worst, stands = {}, 0, 0
    for f in range(len(cast) * 14 // 4):
        at = f * 4 * 256 // 14
        w, phase = cast[at >> 8], at & 255
        g = gait.frame(k, w, skin, phase, at >> 8)
        wide = len(skins.POSES[g.pose][0])
        now = {}
        for foot, x in g.stands if w.v else ():
            screen = w.px(phase) + (wide // 2 - x if w.left else x - wide // 2)
            lo, hi, left = put.get(foot, (screen, screen, w.left))
            if left != w.left:
                lo = hi = screen
            now[foot] = (min(lo, screen), max(hi, screen), w.left)
            worst, stands = max(worst, now[foot][1] - now[foot][0]), stands + (foot in put)
        put = now
    return worst, stands


@pytest.mark.parametrize("name", SKINS)
def test_it_follows_its_state_and_comes_to_rest_near_it(name):
    who, skin = SKINS[name]
    x, xs = 200.0, []
    for d, _ in ABOUT:
        x += d
        xs.append(x)
    cast = goes(skin, who, ABOUT)[1:]
    behind = [abs(w.x / gait.U - x) for w, x in zip(cast, xs, strict=True)]
    assert max(behind) < 36
    assert behind[-1] <= max(skin.lag, gait.HURRY_LAG) and cast[-1].v == 0
    assert cast[-1].act == gait.LIE


@pytest.mark.parametrize("name", SKINS)
def test_it_starts_and_stops_gently(name):
    who, skin = SKINS[name]
    speed = [abs(w.v) for w in goes(skin, who, ABOUT)]
    for a, b in pairwise(speed):
        assert b - a <= gait.EASE
        assert a - b <= max(gait.EASE, skin.pace * gait.U)


def test_standing_still_the_feet_are_still():
    for who, skin in SKINS.values():
        cast = goes(skin, who, [(0, eco.GRAZE)] * 40)
        assert {w.x for w in cast} == {cast[0].x}
        feet = {skins.POSES[gait.frame(0, w, skin, p, t).pose][-1] for t, w in enumerate(cast[8:]) for p in (0, 128)}  # fmt: skip
        assert len(feet) <= 2  # as it eats, and as it looks up


def test_a_change_of_mind_for_a_step_does_not_show():
    w = goes(skins.DEER_SKIN, 1, [(0, eco.GRAZE)] * 6)[-1]
    flick = [(0, m) for m in (eco.REST, eco.GRAZE, eco.FLEE, eco.GRAZE, eco.REST, eco.GRAZE)]
    assert {a.act for a in goes(skins.DEER_SKIN, 1, [(0, eco.GRAZE)] * 6 + flick)[7:]} == {w.act}
    walking = [(1.5, eco.GRAZE)] * 20
    ran = goes(skins.DEER_SKIN, 1, [*walking, (1.5, eco.FLEE), *walking])
    assert not any(a.run for a in ran)


def test_a_small_step_back_does_not_turn_it():
    shaky = [(0.8, eco.GRAZE), (-0.8, eco.GRAZE)] * 30
    for who, skin in SKINS.values():
        assert not any(w.left for w in goes(skin, who, shaky))


def test_animals_of_a_kind_are_out_of_step():
    skin = skins.DEER_SKIN
    poses = [
        [gait.frame(k, w, skin, 128, t).pose for t, w in enumerate(goes(skin, 1, ROAM, k=k))]
        for k in range(3)
    ]
    assert poses[0] != poses[1] and poses[1] != poses[2]


def test_a_catch_is_a_leap_and_a_puff_and_then_the_hunter_lies():
    four = atlas.WORLDS["mountain"].skins
    prey, fox = beast(200, 0, eco.FLEE), beast(195, 2, eco.HUNT)
    cast = [gait.begin(k, b, four[b.who]) for k, b in enumerate((prey, fox))]
    cast = gait.step(cast, [beast(200, 0, eco.CAUGHT), fox], four)
    assert [w.act for w in cast] == [gait.PUFF, gait.STRIKE] and cast[0].depth == cast[1].depth
    fed = beast(196, 2, eco.GRAZE, sated=True)
    seen = []
    for _ in range(8):
        cast = gait.step(cast, [beast(0, alive=False), fed], four)
        seen.append([w.act for w in cast])
    assert [s[0] for s in seen[: gait.PUFFS]] == [gait.PUFF] * (gait.PUFFS - 1) + [gait.GONE]
    assert seen[-1] == [gait.GONE, gait.LIE]


def test_a_walker_fits_the_bytes_it_is_said_to():
    who, skin = SKINS["fox"]
    for w in goes(skin, who, ABOUT):
        assert all(-(2**15) <= v < 2**15 for v in (w.x, w.v)) and 0 <= w.depth < 256
        assert 0 <= w.act < 8 and 0 <= w.count < 8
    assert gait.BYTES == 2 + 2 + 1 + 1


def test_flyers_beat_and_glide():
    skin = skins.BIRD_SKIN
    at = lambda x: gait.Walker(x * gait.U, act=gait.STAND)
    poses = [gait.wings(0, at(x), skin, 256).pose for x in range(48)]
    assert len(set(poses)) == 3
    runs = np.diff(np.flatnonzero(np.array(poses[1:]) != np.array(poses[:-1])))
    assert runs.max() >= 8  # a glide
