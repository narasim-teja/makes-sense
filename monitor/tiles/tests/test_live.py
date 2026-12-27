"""tiles.live: the palette groups made while a world is drawn."""

from dataclasses import replace

import numpy as np
import pytest

from tiles import atlas, canvas, gait, landscape, live, palette, worlds
from tiles import ecosystem as eco

I, NAMES = worlds.I, tuple(atlas.WORLDS)
CODES = tuple(range(0, 2 * (755 + canvas.PER), 2))
COLOURS = np.zeros((worlds.NINKS, 3), np.int64)


def display(name):
    return live.Display(CODES, palette.world_groups(name))


def drawn(frame) -> set[int]:
    return {op[1] for op in frame.ops if op[0] == "cell"}


def cells_of(*those) -> np.ndarray:
    """A picture whose first cells have these inks in equal bands, and the rest plain grass."""
    px = np.full((canvas.CELLS, canvas.CH * canvas.CW), I["GRASS"])
    for c, names in enumerate(those):
        px[c] = np.repeat([I[n] for n in names], -(-px.shape[1] // len(names)))[: px.shape[1]]
    return canvas.whole(px)


# four inks that no fitted group has together, of colours far apart
ODD = ("SUN", "BLOOM_RED", "GRASS", "WATER_DARK")


def test_a_cell_no_fitted_group_draws_has_its_own_four_exactly():
    d = display("mountain")
    ink = cells_of(ODD)
    d.show(ink, COLOURS)
    assert d.pick[0] >= live.FIXED and max(d.pick[1:]) < live.FIXED
    assert (live.picture(d, ink, np.arange(worlds.NINKS))[: canvas.CH, : canvas.CW] == ink[: canvas.CH, : canvas.CW]).all()  # fmt: skip


def test_a_made_group_serves_every_cell_it_suits_and_is_free_once_none_shows_it():
    d = display("mountain")
    d.show(cells_of(ODD, ODD[::-1]), COLOURS)
    assert d.pick[0] == d.pick[1] >= live.FIXED and sum(g > 0 for g in d.gain) == 1
    d.show(cells_of(), COLOURS)
    d.show(cells_of(), COLOURS)
    assert not any(d.gain)


def test_what_falls_asks_for_no_group():
    d = display("mountain")
    ink = cells_of()
    d.show(ink, COLOURS)
    wet = ink.copy()
    wet[::3, ::3] = I["RAIN"]
    d.show(wet, COLOURS)
    assert not any(d.gain)


@pytest.mark.parametrize("name", NAMES)
def test_no_group_changes_while_a_cell_shows_it_and_a_still_picture_settles(name):
    """Animals put anywhere, frame after frame, more than there are groups for; then nothing moves."""
    w = eco.new([5], [eco.BIOMES[name]])
    w.t[:] = eco.YEAR_DAYS // 2 * eco.DAY + eco.DAY // 2
    base = worlds.View.of(w, atlas.WORLDS[name])
    rng, d, before = np.random.default_rng(2), display(name), None
    for turn in range(40):
        if turn < 14:
            cast = [gait.Walker(int(x), 0, int(rng.integers(0, 50)), act=gait.STAND) for x in rng.integers(0, landscape.W * gait.U, eco.SLOTS)]  # fmt: skip
            ink = worlds.inks(replace(base, cast=cast, who=np.arange(eco.SLOTS) % 4))
        f = d.show(ink, COLOURS)
        if before is not None:
            pick, made = before
            kept = [c for c in range(canvas.CELLS) if c not in drawn(f)]
            for g in {pick[c] for c in kept if pick[c] >= live.FIXED}:
                assert (d.made[g - live.FIXED] == made[g - live.FIXED]).all()
            changed = {k for k in range(live.LIVE) if (made[k] != d.made[k]).any()}
            assert not changed & {
                p - live.FIXED for p in pick
            }  # nor while one did as the frame began
        before = list(d.pick), d.made.copy()
    assert not f.ops and not d.clearing


def test_the_rule_draws_what_the_chip_drew_besides():
    d = display("island")
    ink = cells_of(ODD)
    d.show(ink, COLOURS)
    assert not d.show(ink, COLOURS).ops
    assert drawn(d.show(ink, COLOURS, also={0, 7})) == {0, 7}


@pytest.mark.parametrize("name", NAMES)
def test_an_animals_px_count_more_in_a_cells_own_four(name):
    """Before a bush at the shore: a fox keeps its colour, and the bush or the shore gives one up."""
    g = palette.world_groups(name)
    h = np.zeros(worlds.NINKS, np.int64)
    for n, px in {"GRASS": 60, "WATER_ROCK": 40, "LEAF": 34, "LEAF_DARK": 34, "HUNTER": 36, "HUNTER_DARK": 12}.items():  # fmt: skip
        h[I[n]] = px
    assert I["HUNTER"] in live.own(h, g)
    animals = [I[n] for n in palette.ANIMALS.split()]
    assert (g.own[animals] == palette.LIVELY[palette.ANIMALS] * g.weight[animals]).all()
