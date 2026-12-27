"""The worlds' rule (tiles.worlds) on the rows of tiles.atlas: what a frame draws, from states of tiles.ecosystem."""

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tiles import atlas, canvas, gait, garden, landscape, live, palette, skins, worlds
from tiles import ecosystem as eco
from tiles.chip import tables

NAMES = list(atlas.WORLDS)
I = worlds.I


def world(name, seed=5, year=0.5, hour=0.45, steps=0):
    w = eco.new([seed], [eco.BIOMES[name]])
    w.t[:] = round(year * eco.YEAR_DAYS) * eco.DAY + round(hour * eco.DAY)
    for _ in range(steps):
        eco.step(w, np.zeros(1, int))
    return w


def view(name, rain=None, snow=None, **k):
    w = world(name, **k)
    if rain is not None:
        w.rain[:] = rain
    if snow is not None:
        w.column[0, :, eco.SNOW] = snow
    return worlds.View.of(w, atlas.WORLDS[name])


def count(ink, *names):
    return int(np.isin(ink, [I[n] for n in names]).sum())


def test_the_rule_is_ints_only():
    """No true division, no number with a point in what is drawn or in how the animals go."""
    for module, plain in ((worlds, ("FROST", "SATED")), (gait, ())):
        tree = ast.parse(Path(module.__file__).read_text())
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Div), module.__name__
            if isinstance(node, ast.Constant):
                assert not isinstance(node.value, float), (module.__name__, node.lineno)
        assert all(isinstance(getattr(module, n), int) for n in plain)
    v = view("snowfield", rain=0.9, snow=0.4)
    assert worlds.inks(v).dtype.kind == "i" and worlds.colours(v).dtype.kind == "i"


@pytest.mark.parametrize("name", NAMES)
def test_every_world_draws_in_every_season_and_light(name):
    for year in (0, 0.25, 0.5, 0.75):
        for hour in (0.0, 0.25, 0.5):
            v = view(name, year=year, hour=hour)
            ink, c = worlds.inks(v), worlds.colours(v)
            assert (
                ink.shape == (landscape.H, landscape.W)
                and 0 <= ink.min()
                and ink.max() < worlds.NINKS
            )
            assert c.shape == (worlds.NINKS, 3) and 0 <= c.min() and c.max() <= 255


def test_no_two_worlds_look_alike():
    looks = [worlds.colours(v)[worlds.inks(v)] for v in map(view, NAMES)]
    for i, a in enumerate(looks):
        for b in looks[:i]:
            assert np.abs(a - b).mean() > 15


@pytest.mark.parametrize("name", NAMES)
def test_a_season_and_the_light_are_colours_only(name):
    v = view(name)
    other = replace(v, year=0, frame=9)
    assert (worlds.inks(v) == worlds.inks(other)).all()
    assert (worlds.colours(v) != worlds.colours(other)).any()


@pytest.mark.parametrize("name", NAMES)
def test_between_steps_only_what_moves_does(name):
    w = world(name, steps=40)
    walks = [gait.Walker(3200 + 640 * k, 40, 3, act=gait.STAND) for k in range(4)]
    v = worlds.View.of(w, atlas.WORLDS[name], cast=walks + [gait.Walker()] * 12)
    still = worlds.inks(replace(v, cast=[gait.Walker()] * 16))
    pics = [worlds.inks(replace(v, phase=p)) for p in (0, 90, 200)]
    assert (pics[0] != pics[2]).any()
    for p, ink in zip((0, 90, 200), pics, strict=True):
        touched = np.zeros_like(still, bool)
        for s, _ in worlds.sprites(replace(v, phase=p)):
            rows = worlds.POSE_ROWS[s.pose]
            touched[max(0, s.y0) : s.y0 + len(rows), max(0, s.x0) : s.x0 + len(rows[0])] = True
        assert (ink == still)[~touched].all()


@pytest.mark.parametrize("name", NAMES)
def test_a_frame_has_glyphs_enough_and_no_cell_waits(name):
    g = palette.world_groups(name)
    disp = live.Display(tuple(range(0, 2 * (755 + canvas.PER), 2)), g)
    for year, hour, rain, snow in (
        (0.5, 0.5, 0.2, 0),
        (0.0, 0.95, 1.0, 0.5),
        (0.75, 0.25, 0.9, 0.2),
    ):
        v = view(name, year=year, hour=hour, rain=rain, snow=snow)
        ops = disp.show(worlds.inks(v), worlds.colours(v)).ops
        assert len({op[1] for op in ops if op[0] == "load"}) <= canvas.CELLS
        assert all(c >= 0 for c in disp.code)
        its = [canvas.fnv(bytes(c.astype(np.uint8))) for c in canvas.cells(worlds.inks(v))]
        assert all(
            h in (i, None) for h, i in zip(disp.hash, its, strict=True)
        )  # None: once more, for a group


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("rain", [0.45, 1.0])
def test_a_cloud_is_one_ink_so_that_it_makes_no_hole_in_the_sun(name, rain):
    v = view(name, rain=rain)
    y, x = np.mgrid[0 : landscape.H, 0 : landscape.W].astype(np.int64)
    seen = 0
    for k in range(worlds.CLOUDS):
        out = worlds.cloud(v, k, np.full(x.shape, -1), x, y)
        seen += (out >= 0).any()
        assert len(np.unique(out[out >= 0])) <= 1
    assert seen


def test_snow_lies_where_the_state_has_it_with_no_edge_at_a_column():
    snow = np.zeros(garden.COLS)
    snow[50:] = 0.9
    ink = worlds.inks(view("mountain", snow=snow))
    white = np.isin(ink[215:245], [I["SNOW_LIT"], I["SNOW_DARK"]]).mean(0)
    assert white[80:250].max() == 0 and white[350:420].mean() > 0.8
    edge = white[250:350]
    assert edge.max() > 0.3 and np.abs(np.diff(edge)).max() < 0.5
    shares = [count(worlds.inks(view("mountain", snow=s)), "SNOW_LIT") for s in (0, 0.2, 0.4, 0.8)]
    assert shares == sorted(shares) and shares[-1] > 2 * shares[0]


def test_what_falls_is_snow_where_it_freezes():
    w = world("snowfield")
    w.rain[:], w.warmth[:] = 1, 0.1
    cold = worlds.View.of(w, atlas.WORLDS["snowfield"])
    w.warmth[:] = 0.6
    warm = worlds.View.of(w, atlas.WORLDS["snowfield"])
    assert count(worlds.inks(cold), "RAIN") == 0 and count(worlds.inks(warm), "RAIN") > 500


def test_rain_brings_clouds():
    clouds = [
        count(worlds.scenery(v := view("desert", rain=r), *np.meshgrid(np.arange(480), np.arange(270))), "CLOUD_LIT", "STORM_LIT")
        for r in (0.0, 0.4, 1.0)
    ]  # fmt: skip
    assert clouds[0] < clouds[1] < clouds[2] and v.rain > landscape.ONE - 2**16


@pytest.mark.parametrize("name", NAMES)
def test_the_suns_path_lies_on_the_water_and_thins_out_before_the_shore(name):
    lit, rows = (
        np.zeros(2),
        np.zeros(2),
    )  # by the near shore, and out on the lake: the path's px, and those that might be
    for seed in range(5, 11):
        for hour in (0.3, 0.4, 0.5, 0.65, 0.7):
            v = replace(view(name, seed=seed, rain=0, hour=hour), cast=[gait.Walker()] * eco.SLOTS)
            ground = landscape.ground_line(v, np.arange(landscape.W))
            path = worlds.inks(v) == I["WATER_GLINT"]
            y, x = np.nonzero(path)
            sx = landscape.sun(v)[0]
            assert (y >= landscape.WATER).all() and (y < ground[x]).all()
            assert not len(x) or np.abs(x - sx).max() < 48  # a path, not a field
            y, x = np.mgrid[landscape.WATER : landscape.H, max(0, sx - 8) : sx + 9]
            near = ground[x] - y
            for k, there in enumerate(
                ((near > 0) & (near < 5), (near > 15) & (y < landscape.WATER + 30))
            ):
                lit[k] += path[y, x][there].sum()
                rows[k] += there.sum()
    by_the_shore, out = lit / rows
    assert out > 0.2 and by_the_shore < out / 3


def test_rain_puts_the_suns_path_out():
    paths = [count(worlds.inks(view("island", hour=0.65, rain=r)), "WATER_GLINT") for r in (0.4, 0.7, 1.0)]  # fmt: skip
    assert paths[0] > paths[1] > paths[2] == 0


@pytest.mark.parametrize("name", NAMES)
def test_the_lake_is_one_water_whatever_its_level(name):
    v = view(name)
    v.columns = v.columns.copy()
    v.columns[:, eco.KIND] = 0  # where plants may stand is the level's to say
    low = replace(v, glob=v.glob.copy())
    low.glob[3] += 30 << worlds.STATE_PX
    assert (worlds.inks(v) == worlds.inks(low)).all()


@pytest.mark.parametrize("name", NAMES)
def test_the_halo_ends_where_a_cloud_begins(name):
    y, x = np.mgrid[0 : landscape.H, 0 : landscape.W].astype(np.int64)
    base, met, shown = view(name, rain=0.45, hour=0.45), 0, 0
    for t in range(0, 24_000, 400):
        v = replace(base, t=base.t + t)
        halo = np.isin(
            worlds.inks(replace(v, cast=[gait.Walker()] * eco.SLOTS)), [I["GLOW1"], I["GLOW2"]]
        )
        clouds = np.zeros_like(halo)
        for k in range(worlds.CLOUDS):
            blank = np.zeros((landscape.H, landscape.W), np.int64)
            clouds |= worlds.cloud(v, k, blank, x, y) != 0
        beside = clouds[1:] & halo[:-1] | halo[1:] & clouds[:-1]
        shown, met = shown + bool(halo.any()), met + int(beside.sum())
    assert shown > 20 and met < 5 * shown  # at the most they touch


@pytest.mark.parametrize("name", NAMES)
def test_a_nearer_peak_hides_those_behind_it(name):
    """Each px below a peak's own line is its, or a nearer one's: no peak is cut off by an upright edge."""
    w = atlas.WORLDS[name]
    land = w.land(5)
    y, x = np.mgrid[0 : landscape.H, 0 : landscape.W].astype(np.int64)
    tops, owner = worlds.peaks(land, x, y, w.far)
    for k in range(len(land.peaks)):
        line = landscape.slope(land, k, x, w.far)
        assert (owner[y >= line] >= k).all() and (line[owner == k] <= y[owner == k])[
            tops[owner == k] < landscape.H
        ].all()


def test_the_aurora_hangs_behind_the_moon_and_its_halo():
    for hour in (0.9, 0.95, 0.0, 0.05, 0.1):
        v = view("snowfield", rain=0, hour=hour)
        y, x = np.mgrid[0 : landscape.H, 0 : landscape.W].astype(np.int64)
        sx, sy, r, moon, _ = landscape.sun(v)
        disc = (x - sx) ** 2 + (y - sy) ** 2 < r * r * v.halo() // 100
        above = worlds.scenery(v, x, y)
        assert moon and not np.isin(above[disc], [I["AURORA_LIT"], I["AURORA_DARK"]]).any()


@pytest.mark.parametrize("name", NAMES)
def test_where_it_is_dry_only_the_lit_tufts_are(name):
    """Dry grass takes no ink from the ground it lies on, nor from its dark tufts."""
    y, x = np.mgrid[0 : landscape.H, 0 : landscape.W].astype(np.int64)
    inks = []
    for moist in (0, 1):
        v = view(name, snow=0)
        v.columns = v.columns.copy()
        v.columns[:, eco.MOIST] = moist * landscape.ONE
        inks.append(np.zeros((landscape.H, landscape.W), np.int64))
        worlds.turf_part(v, inks[-1], x, y, 0 * y)
    dry, wet = inks
    assert (dry == I["DRY"]).any() and not (wet == I["DRY"]).any()
    assert (wet[dry != wet] == I["GRASS_LIT"]).all() and (dry[dry != wet] == I["DRY"]).all()


@pytest.mark.parametrize("name", NAMES)
def test_an_animal_keeps_its_colours_wherever_it_stands(name):
    """At the shore and in the turf, by its own px as the canvas shows them: few are of a clearly different colour."""
    g, body = palette.world_groups(name), [I[n] for n in palette.ANIMALS.split()]
    wrong = own = 0
    for shift in range(0, 440, 40):
        v = view(name, rain=0, snow=0)
        v.who = np.arange(eco.SLOTS) % 3
        v.cast = [gait.Walker(((shift + 97 * k) % 440 + 20) * gait.U, 0, landscape.LANES[k % 3], act=gait.STAND) for k in range(6)]  # fmt: skip
        v.cast += [gait.Walker()] * (eco.SLOTS - 6)
        ink, c = worlds.inks(v), worlds.colours(v)
        disp = live.Display(tuple(range(0, 2 * (755 + canvas.PER), 2)), g)
        disp.show(ink, c)
        shown = live.picture(disp, ink, c)
        its = np.isin(ink, body)
        off = ((shown.astype(int) - c[ink]) ** 2).sum(2) > 1200
        wrong, own = wrong + int((off & its).sum()), own + int(its.sum())
    assert wrong < 0.08 * own


def test_an_inks_weight_changes_no_cells_candidates():
    dist = palette.world_distance(atlas.WORLDS["mountain"])
    inks = palette.world_groups("mountain").inks
    plain, weighed = (canvas.Groups.of(inks, dist, palette.AKIN, w) for w in (None, palette.ink_weight()))  # fmt: skip
    assert plain.candidates == weighed.candidates and (plain.near == weighed.near).all()
    assert (weighed.cost == plain.cost * palette.ink_weight()).all()


def _alone(name, who, act, **k):
    v = view(name)
    v.who = np.full(eco.SLOTS, who)
    v.cast = [gait.Walker(3840, k.pop("v", 0), 22, act=act, **k)] + [gait.Walker()] * 15
    (s, _inks), *_rest = worlds.sprites(v)
    return worlds.POSE_NAMES[s.pose]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("who", [eco.SMALL, eco.LARGE, eco.HUNTER])
def test_each_thing_an_animal_does_looks_different(name, who):
    k = atlas.WORLDS[name].skins[who]
    lies, walks = _alone(name, who, gait.LIE), _alone(name, who, gait.STAND, v=48)
    assert lies == k.lies and walks in {f.pose for f in k.walk}
    assert _alone(name, who, gait.STAND, v=80, run=True) in {f.pose for f in k.run}
    assert _alone(name, who, gait.PUFF, count=2) == "puff_big"
    assert len({lies, walks, "puff_big"}) == 3
    if who == eco.HUNTER:
        assert _alone(name, who, gait.STRIKE) == k.leap and _alone(name, who, gait.CROUCH, v=48) != walks  # fmt: skip


@pytest.mark.parametrize("name", NAMES)
def test_all_sixteen_slots_are_drawn(name):
    v = view(name)
    v.who = np.arange(eco.SLOTS) % 3
    v.cast = [gait.Walker(1300 + 340 * k, 0, 3 + 2 * k, act=gait.STAND) for k in range(eco.SLOTS)]
    assert len(worlds.sprites(v)) == eco.SLOTS
    empty = worlds.inks(replace(v, cast=[gait.Walker()] * eco.SLOTS))
    ink = worlds.inks(v)
    for who in range(3):
        body = I[v.world.skins[who].inks[0]]
        assert (ink == body).sum() > (empty == body).sum() + 200


def test_the_skins_fit_the_words_the_chip_draws_them_from():
    assert sum(len(tables.pose_words(p)) for p in skins.POSES.values()) * 4 < 12_000
