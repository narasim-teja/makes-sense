"""The worlds' rule (tiles.ecosystem): one set of rules for every climate, worlds that do not touch each other, and the
events between creatures happening once."""

import dataclasses

import numpy as np
import pytest

from tiles import ecosystem as eco
from tiles import garden


def worlds(n=8, biome="mountain", seed=600):
    return eco.new(range(seed, seed + n), [eco.BIOMES[biome]] * n)


def still(n):
    return np.zeros(n, int)


def test_a_worlds_step_does_not_depend_on_the_worlds_beside_it():
    many, alone = worlds(6), worlds(1, seed=603)
    for k in range(200):
        press = np.array([0, 1, 2, 3, 4, 0]) if k % 50 < 5 else still(6)
        eco.step(many, press)
        eco.step(alone, press[3:4])
    for f in ("rain", "warmth", "water", "column", "creature"):
        assert np.array_equal(getattr(many, f)[3], getattr(alone, f)[0]), f


def test_a_climate_is_its_numbers_and_not_its_name(monkeypatch):
    """The desert's numbers, in a climate of no name among climates of other names, make the desert's world; a number that differs
    makes another."""
    desert, seeds = eco.BIOMES["desert"], range(600, 602)

    def lived(biome):
        w = eco.new(seeds, [biome] * 2)
        for _ in range(300):
            eco.step(w, still(2))
        return w

    a = lived(desert)
    nameless = eco.Biome(
        eco.Climate(*desert.climate.array()), tuple(eco.Traits(*s.array()) for s in desert.species)
    )
    monkeypatch.setattr(eco, "BIOMES", {"elsewhere": eco.HILLS})
    b = lived(nameless)
    assert np.array_equal(a.creature, b.creature) and np.array_equal(a.column, b.column)
    wetter = dataclasses.replace(desert, climate=dataclasses.replace(desert.climate, rain=0.5))
    assert not np.array_equal(a.column, lived(wetter).column)


@pytest.mark.parametrize("biome", eco.BIOMES)
def test_the_state_stays_in_its_ranges_and_dead_slots_empty(biome):
    w = worlds(8, biome)
    rng = np.random.default_rng(0)
    for _ in range(1500):
        eco.step(w, rng.integers(0, 5, 8))
    unit = [
        w.rain,
        w.warmth,
        *(w.column[..., k] for k in (eco.MOIST, eco.GROWTH, eco.HEALTH, eco.SNOW)),
    ]
    assert all((v >= 0).all() and (v <= 1).all() for v in unit)
    alive = w.creature[..., eco.ALIVE] > 0
    assert (w.creature[~alive] == 0).all()
    assert (w.creature[..., eco.ENERGY] <= 1).all()


def test_a_caught_animal_stays_one_step_and_feeds_one_hunter():
    w = worlds(1)
    w.creature[:] = 0
    rows = [
        (1, eco.SMALL, 400, 1, 0.8, 0, eco.CAUGHT),
        (1, eco.HUNTER, 395, 1, 0.3, 0, eco.HUNT),
        (1, eco.HUNTER, 440, -1, 0.3, 0, eco.HUNT),
    ]
    w.creature[0, : len(rows)] = rows
    e = eco.step(w, still(1))
    assert w.creature[0, 0, eco.ALIVE] == 0
    assert e["fed"][0].tolist()[:3] == [False, True, False]
    assert w.creature[0, 1, eco.ENERGY] > 0.6 and w.creature[0, 2, eco.ENERGY] < 0.31


def test_prey_flees_a_hungry_hunter_and_not_a_fed_one():
    for energy, mode in ((0.3, eco.FLEE), (1.0, eco.GRAZE)):
        w = worlds(1)
        w.t[:] = eco.DAY // 2
        w.creature[:] = 0
        w.creature[0, 0] = (1, eco.SMALL, 400, 1, 1.0, 0, eco.GRAZE)
        w.creature[0, 1] = (1, eco.HUNTER, 440, -1, energy, 0, eco.GRAZE)
        x = w.creature[0, 0, eco.X]
        eco.step(w, still(1))
        assert w.creature[0, 0, eco.MODE] == mode
        if mode == eco.FLEE:
            assert w.creature[0, 0, eco.X] < x


def test_snow_comes_with_cold_and_goes_with_summer():
    w = worlds(4, "snowfield")
    snow = {-1: [], 1: []}
    for k in range(eco.DAY * eco.YEAR_DAYS):
        eco.step(w, still(4))
        if k % 50 == 0:
            for s in snow:
                snow[s] += w.column[s * eco.summer(w) > 0.7][..., eco.SNOW].mean(1).tolist()
    assert np.mean(snow[-1]) > 0.5 + np.mean(snow[1])


def test_only_a_third_of_the_columns_moves_a_step():
    w = worlds(1)
    before = w.column.copy()
    w.creature[:] = 0
    eco.step(w, still(1))
    moved = np.nonzero((w.column != before).any(2)[0])[0]
    assert len(moved) and moved.max() - moved.min() < eco.COLS // eco.THIRDS + 1


def test_a_sampled_biome_is_a_biome():
    b = eco.sample(np.random.default_rng(3))
    values = np.concatenate([b.climate.array(), *(s.array() for s in b.species)])
    assert values.shape == (8 + 4 * 11,) and (values >= 0).all() and (values <= 1).all()
    assert [s.hunts for s in b.species] == [0, 0, 1, 0] and b.species[eco.FLYER].flies == 1


def test_the_hills_are_held_out_of_training():
    rng = np.random.default_rng(0)
    assert eco.held_out(eco.HILLS.climate)
    assert not any(eco.held_out(b.climate) for b in eco.BIOMES.values())
    assert not any(eco.held_out(eco.training_biome(rng).climate) for _ in range(200))


def test_seed_makes_the_plants_where_it_sows_surge():
    """On a land with no bare column, where nothing can sprout."""
    lands = [worlds(4), worlds(4)]
    for w, press in zip(lands, (0, garden.ACTIONS.index("SEED")), strict=True):
        w.creature[:] = 0
        w.column[..., eco.KIND], w.column[..., eco.GROWTH], w.column[..., eco.HEALTH] = 2, 0.3, 1
        for _ in range(20):
            eco.step(w, np.full(4, press))
    more = lands[1].column[..., eco.GROWTH] - lands[0].column[..., eco.GROWTH]
    assert (more.max(1) > 0.15).all() and (more > -1e-9).all()
    assert ((more > 0.01).sum(1) < eco.COLS // 2).all()


def test_call_wakes_the_grazers_and_brings_them_together():
    """On a full land, where no newcomer can enter, and at night."""
    w = worlds(1)
    w.t[:] = 0
    w.creature[:] = 0
    for k in range(eco.SLOTS):
        w.creature[0, k] = (1, k % 2, 100 + 48 * k, 1, 1.0, 0, eco.REST)
    asleep = eco.step(w, still(1))["mode"][0]
    assert (asleep == eco.REST).all()
    w.creature[0, :, eco.X] = np.where(
        np.arange(eco.SLOTS) % 8 < 2, 100, 100 + 48 * np.arange(eco.SLOTS)
    )
    x = w.creature[0, :, eco.X].copy()
    awake = eco.step(w, np.array([garden.ACTIONS.index("CALL")]))["mode"][0]
    assert (awake == eco.GRAZE).all()
    kind = np.arange(eco.SLOTS) % 2
    gap = (
        np.abs(x[:, None] - x[None])
        + np.where(kind[:, None] == kind[None], 0, 1e9)
        + 1e9 * np.eye(eco.SLOTS)
    )
    far = gap.min(1) > eco.GATHERED
    assert far.any()
    ran = np.abs(w.creature[0, :, eco.X] - x) > 5
    assert ran[far].all() and not ran[~far].any()
