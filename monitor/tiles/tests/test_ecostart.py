"""A new world in integers (tiles.ecostart) against the teacher's own (tiles.ecosystem.new): the same rule on the same draws, and
over many seeds the same kind of world."""

import numpy as np
import pytest

from tiles import ecostart, garden
from tiles import ecosystem as eco
from tiles.ecointeger import P1, T1, q24
from tiles.integer import ONE

BIOMES = [*eco.BIOMES.values(), eco.HILLS]
MANY = 300


@pytest.fixture(scope="module", params=range(len(BIOMES)), ids=[*eco.BIOMES, "hills"])
def both(request):
    """MANY worlds of a biome, ours and the teacher's."""
    biomes = [BIOMES[request.param]] * MANY
    return ecostart.new(range(MANY), biomes), eco.new(range(MANY), biomes)


class Points:
    """A generator whose normal draws are these, in turn."""

    def __init__(self, points):
        self.points = list(points)

    def standard_normal(self, n):
        out, self.points = self.points[:n], self.points[n:]
        return np.array(out)


def test_the_ground_is_the_gardens_line_between_the_same_points():
    for seed in range(20):
        p = ecostart.normals(ecostart.draws(seed)[ecostart.GROUND : ecostart.COLUMN])
        unit = 2**ecostart.NQ
        want = garden.smooth_noise(Points(p / unit), eco.W, ecostart.OCTAVES, ecostart.SPANS)
        want = want[np.arange(eco.COLS) * garden.COLUMN + garden.COLUMN // 2]
        got = ecostart.heights(p) / (unit * 2 ** (ecostart.OCTAVES - 1))
        assert np.abs(got - want).max() < 1e-4


def test_the_highest_and_lowest_points_stay_in_32_bits_and_above_zero():
    for u in (0, ONE - 1):
        p = ecostart.normals(np.full(ecostart.SUM * ecostart.POINTS, u))
        total = np.abs(p).max() * (eco.W - 1) * (2**ecostart.OCTAVES - 1)
        assert total < ecostart.ABOVE * (eco.W - 1) and total + ecostart.ABOVE * (eco.W - 1) < 2**31
        assert np.abs(ecostart.heights(p) * ecostart.RISE + ecostart.LEVEL * P1).max() < 2**31


def test_the_normal_draws_are_normal():
    u = np.concatenate([ecostart.draws(s)[ecostart.GROUND : ecostart.COLUMN] for s in range(200)])
    n = ecostart.normals(u) / 2**ecostart.NQ
    assert abs(n.mean()) < 0.04 and abs(n.std() - 1) < 0.03
    assert abs((np.abs(n) > 2).mean() - 0.0455) < 0.008


def test_what_a_seed_does_not_choose_is_the_teachers(both):
    a, b = both
    assert (a.climate == np.round(b.climate * T1)).all() and (
        a.traits == np.round(b.traits * T1)
    ).all()
    for k in (eco.ALIVE, eco.WHO, eco.AGE, eco.MODE):
        assert (a.creature[..., k] == b.creature[..., k]).all()
    assert np.abs(a.creature[..., eco.ENERGY] / ONE - b.creature[..., eco.ENERGY]).max() < 1e-6
    assert np.abs(a.glob[:, :3] / ONE - np.stack([b.rain, b.wind, b.warmth], 1)).max() < 1e-4
    assert np.abs(a.column[..., eco.MOIST] / ONE - b.column[..., eco.MOIST]).max() < 1e-4
    assert not a.column[..., eco.SNOW].any()
    rest = a.ground.max(1) / P1 - eco.LAKE_REST - eco.SEA * b.climates("sea")
    assert np.abs(a.glob[:, 3] / P1 - rest).max() < 0.01


def test_what_a_seed_chooses_is_spread_as_the_teachers(both):
    a, b = both
    kind, other = a.column[..., eco.KIND], b.column[..., eco.KIND]
    for k in range(5):
        assert abs((kind == k).mean() - (other == k).mean()) < 0.03, k
    grown, theirs = a.column[..., eco.GROWTH] / ONE, b.column[..., eco.GROWTH]
    assert grown[kind > 0].min() >= 0.299 and grown.max() <= 1
    assert abs(grown[kind > 0].mean() - theirs[other > 0].mean()) < 0.02
    ground = a.ground / P1
    assert abs(ground.mean() - b.ground.mean()) < 6
    assert 0.85 < ground.std() / b.ground.std() < 1.15
    x = a.creature[:, : len(ecostart.STARTERS), eco.X] / P1
    assert x.min() >= eco.COVER and x.max() <= eco.W - eco.COVER and abs(x.mean() - eco.W / 2) < 12
    left = (a.creature[:, : len(ecostart.STARTERS), eco.DIR] < 0).mean()
    assert abs(left - 0.5) < 0.04
    year = eco.DAY * eco.YEAR_DAYS
    assert a.t.min() >= 0 and a.t.max() < year and abs(a.t.mean() / year - 0.5) < 0.06


def test_nothing_grows_under_the_lake_and_a_bare_column_is_bare(both):
    a, _ = both
    under = garden.under_lake(a.ground, a.glob[:, 3:], garden.SHORE * P1)
    assert under.any()
    assert not a.column[under][:, eco.KIND : eco.HEALTH + 1].any()
    bare = a.column[..., eco.KIND] == 0
    assert not a.column[bare][:, eco.GROWTH : eco.HEALTH + 1].any()
    assert (a.column[~bare][:, eco.HEALTH] == ONE).all()


def test_everything_is_an_integer(both):
    a, _ = both
    for name in ("t", "climate", "traits", "ground", "glob", "column", "creature"):
        assert getattr(a, name).dtype == np.int64, name


def test_each_seed_is_a_world_of_its_own_and_the_next_seed_is_new():
    grounds = {ecostart.new([s], [eco.HILLS]).ground.tobytes() for s in range(50)}
    assert len(grounds) == 50
    seeds = {ecostart.next_seed(600, ms) for ms in range(2000)}
    assert len(seeds) > 1990 and all(0 <= s < ecostart.SEEDS for s in seeds)
    assert ecostart.next_seed(600, 5) != ecostart.next_seed(601, 5)
    assert q24(0.3) == round(0.3 * ONE)
