"""The layers every world shares (tiles.landscape), the light (tiles.light) and the cells' slots (tiles.canvas), as a world uses
them."""

from dataclasses import replace

import numpy as np
import pytest

from tiles import atlas, canvas, gait, garden, landscape, light, live, palette, worlds
from tiles import ecosystem as eco

I = worlds.I
CODES = tuple(range(0, 2 * 784, 2))  # as many glyphs as the MT9700 has room for


def view(name="mountain", rain=None, hour=0.45, steps=0):
    w = eco.new([600], [eco.BIOMES[name]])
    w.t[:] = eco.YEAR_DAYS // 2 * eco.DAY + round(hour * eco.DAY)
    for _ in range(steps):
        eco.step(w, np.zeros(1, int))
    if rain is not None:
        w.rain[:] = rain
    return worlds.View.of(w, atlas.WORLDS[name], cast=[gait.Walker()] * eco.SLOTS)


def test_the_sky_is_on_top_and_the_near_grass_below():
    ink = worlds.inks(view(rain=0))
    assert set(np.unique(ink[0])) == {I["SKY0"]}
    k = np.isin(ink, [I["PINE"], I["GRASS_DARK"]])
    assert k[-1, ::2].mean() > 0.4


def test_rain_draws_streaks_and_a_dry_world_none():
    assert (worlds.inks(view(rain=0.95)) == I["RAIN"]).any()
    assert not (worlds.inks(view(rain=0.1)) == I["RAIN"]).any()


def test_a_step_moves_the_rain_of_a_quarter_of_the_cells():
    a = view(rain=1.0)
    streaks = [canvas.cells(worlds.inks(v)) == I["RAIN"] for v in (a, replace(a, t=a.t + 1))]
    moved = (streaks[0] != streaks[1]).any(1).mean()
    assert streaks[0].any(1).mean() > 0.7
    assert 0.1 < moved < 0.35


def test_the_near_grass_stays_within_its_rows():
    y, x = np.mgrid[0 : landscape.H, 0 : landscape.W].astype(np.int64)
    for seed in range(200):
        out = np.full(x.shape, -1)
        landscape.near_grass(
            replace(view(), land=landscape.Land(seed, ())), out, x, y, "PINE", "DRY"
        )
        assert (out[: landscape.H - landscape.NEAR_ROWS] == -1).all()


def test_day_and_night_are_the_palette():
    keys = worlds.keys(atlas.WORLDS["mountain"], 0)
    day, night = light.colours(1 << 14, 0, 0, keys), light.colours(0, 0, 0, keys)
    assert day.shape == (worlds.NINKS, 3) and (day != night).any()
    assert (day == keys[:, 2]).all() and (night == keys[:, 0]).all()


def test_the_flicker_changes_only_the_waters_and_the_stars_colours():
    keys = worlds.keys(atlas.WORLDS["mountain"], 0)
    a, b = light.colours(9000, 0, 0, keys), light.colours(9000, 0, 5, keys)
    moved = {worlds.INKS[i] for i in np.nonzero((a != b).any(1))[0]}
    assert moved <= {"WATER_STREAK", "WATER_GLINT", "STAR_A", "STAR_B"} and moved


@pytest.mark.parametrize("name", list(atlas.WORLDS))
def test_every_ink_has_groups_to_choose_among(name):
    g = palette.world_groups(name)
    assert g.inks.shape == (live.FIXED, canvas.PER)
    assert all(c and list(c) == sorted(c) for c in g.candidates)


def test_no_slot_is_loaded_while_a_cell_shows_it():
    disp = live.Display(CODES, palette.world_groups("mountain"))
    shown = {}
    for k in range(4):
        v = view(hour=0.2 + 0.2 * k, steps=40 * k, rain=0.9 if k == 2 else None)
        for op in disp.show(worlds.inks(v), worlds.colours(v)).ops:
            if op[0] == "load":
                assert op[1] not in shown.values()
            else:
                shown[op[1]] = op[2]
    assert len(shown) == canvas.CELLS


def test_a_sprout_shows_once_its_seed_has_landed():
    """From a press on: nothing of the sprout but its seed in the air, then the plant, as if it had always stood."""
    v = view()
    c = next(c for c in range(30, garden.COLS) if landscape.plant_place(v, c))
    at = lambda ms: worlds.inks(
        replace(v, sprouted=np.where(np.arange(garden.COLS) == c, ms, landscape.LANDED))
    )
    stands = worlds.inks(v)
    assert (at(landscape.SEED_FLIGHT + 8 * landscape.SEED_WAIT) == stands).all()
    assert (at(500) == I["WHITE"]).sum() > (stands == I["WHITE"]).sum()
