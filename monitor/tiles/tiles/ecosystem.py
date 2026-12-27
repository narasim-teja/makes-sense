"""The rule that makes the worlds, and the model's teacher: ecosystems of many climates under one set of rules, many worlds a call.

Nothing here asks which climate it is. A world is a land, a Climate (how much it rains, how warm it is, how far its seasons
swing...) and four species, each a row of traits (its speed, its sight, what it eats...); a desert and a snowfield
differ only in those numbers, so a model that reads them can be asked about climates and species it never saw.

- Weather returns to the climate's mean, which the year moves; it snows where rain meets cold, snow covers the ground and
  its plants, and melts into the soil.
- Plants grow by light, water and warmth. A third of the columns moves each step, at three times the rate: the
  chip then has the same work every step.
- Creatures sense the nearest thing that hunts them, that they hunt, and of their own kind, and are in one mode: they
  GRAZE (or roam), REST, FLEE, HUNT, or are CAUGHT. A walker among the trees at the view's sides is in cover: no hunter sees it.
- A hunt ends in one decision, the prey's: near a hunter it may be CAUGHT, and stays one step so; on the next the nearest
  hunter feeds and the slot empties. Two slots never decide the same event.

Arrays are B worlds x ...; every draw is garden.hash3 of (world, step, place). x in px of garden.W.
"""

from dataclasses import dataclass, fields, replace

import numpy as np

from . import garden
from .garden import COLS, COLUMN, COVER, W

SLOTS, SPECIES = 16, 4
SMALL, LARGE, HUNTER, FLYER = range(
    SPECIES
)  # what the renderer dresses each world's four species as
GRAZE, REST, FLEE, HUNT, CAUGHT = range(5)
THIRDS = 3  # the columns move a third a step
THIRD = (
    np.arange(COLS) * THIRDS // COLS
)  # which one each is in: those move at whose turn t % THIRDS it is
YEAR_DAYS = 8
DAY = 1200  # steps: the teacher's own; the clocks are phases, so a chip may run them at any rate


@dataclass(frozen=True)
class Climate:
    """A climate's numbers, each about 0..1 (what the model reads)."""

    rain: float  # the mean the rain returns to
    storms: float  # how far it wanders
    warmth: float  # the year's mean
    swing: float  # how far summer and winter part
    drying: float  # how fast soil dries
    growth: float  # how fast plants grow
    cover: float  # how much of the land holds plants when it starts
    sea: float  # how high the lake stands

    def array(self) -> np.ndarray:
        return np.array([getattr(self, f.name) for f in fields(self)])


@dataclass(frozen=True)
class Traits:
    """A species' numbers, each about 0..1."""

    speed: float = 0.4  # roaming, of ROAM px a step
    run: float = 0.6  # fleeing or hunting, of RUN px a step
    sight: float = 0.5  # of SIGHT px
    size: float = 0.3
    hunger: float = 0.35  # of HUNGER a step
    hunts: float = 0  # 1: eats the smaller; 0: plants
    flies: float = 0
    herds: float = 0  # how strongly it keeps by its kind
    breeds: float = 0.4  # of BREED a step, well fed
    cold: float = 0.5  # how little cold costs it
    wakes: float = 1  # 1 by day, 0 by night

    def array(self) -> np.ndarray:
        return np.array([getattr(self, f.name) for f in fields(self)])


TRAIT = {f.name: k for k, f in enumerate(fields(Traits))}
ROAM, RUN, SIGHT = 4.0, 14.0, 300.0
HUNGER, BREED = 0.0045, 0.002
BITE = 0.03  # the most a step's bite takes from a plant
STUB = (
    0.03  # what grazing leaves, to grow again: droughts, cold and the lake kill plants, not teeth
)
ROOT = 0.01  # a plant smaller than this is gone
FEEDS = 1.5  # energy a bite brings, times what it took
PREY_RATIO = 1.6  # a hunter hunts what is smaller than this many times its size
PLANT_PACE = (
    0.25  # of garden.GROWTH: slow enough that the land, not the slots, says how many can graze
)
MEAL = 1.1  # energy a catch brings, times the prey's size over the hunter's
CATCH = 18.0  # px: a prey this near its hunter may be caught
CAUGHT_CHANCE = 0.35  # a step, that near
TIRES = 0.002  # a step: a hunter gives up the chase
SATED = 0.9  # a hungry grazer lingers where there is food until it has this much
PEACE = 0.72  # a hunter above this energy leaves prey alone
# a step: the species drawn comes from beyond the view, when the land has none of it, and when it has
RETURN, WANDER = 0.004, 0.0003
# energies: what a birth takes from the parent, what the young has, what a wanderer comes with
BIRTH_COSTS, BORN_WITH, COMES_WITH = 0.35, 0.5, 0.8
SPROUT = 0.05  # how grown a plant is that the wind sowed (garden.SEED_GROWTH: that a press did)
# the lake, px above the lowest ground: its bounds, where it rests, and how much higher a climate's sea stands it
LAKE_LOW, LAKE_HIGH, LAKE_REST, SEA = 2, 60, 4, 36
ROOM = 3  # slots births leave free, so wanderers can still come
# A press shows on a full land too. SEED: the plants already standing where it sows surge, so much a step they are in reach.
# CALL: grazers wake and run to their own kind until this near.
SURGE = 0.015
GATHERED = 60.0  # px
FROST = 0.35  # warmth under which rain is snow


@dataclass(frozen=True)
class Biome:
    climate: Climate
    species: tuple[Traits, Traits, Traits, Traits]


# The points of the space the worlds are drawn at. Training samples round and between them (sample).
BIOMES = {
    # deep winters, rich summers: hares breed fast and boom, deer herd, foxes follow
    "mountain": Biome(
        Climate(rain=0.35, storms=0.5, warmth=0.5, swing=0.5, drying=0.4, growth=0.6, cover=0.6, sea=0.4),
        (Traits(size=0.2, breeds=0.8, run=0.6, sight=0.3), Traits(size=0.8, herds=0.8, breeds=0.2, run=0.6, sight=0.4, hunger=0.45),
         Traits(size=0.5, hunts=1, speed=0.5, run=0.72, sight=0.7, hunger=0.1, breeds=0.15), Traits(size=0.1, flies=1, speed=0.9)),
    ),
    # long droughts broken by storms: sparse, slow, awake at night
    "desert": Biome(
        Climate(rain=0.08, storms=0.9, warmth=0.85, swing=0.15, drying=0.9, growth=0.35, cover=0.25, sea=0.05),
        (Traits(size=0.15, wakes=0, hunger=0.12, breeds=0.35, run=0.75, sight=0.5), Traits(size=0.85, hunger=0.2, speed=0.55, run=0.8, breeds=0.1, herds=0.5, sight=0.6),
         Traits(size=0.5, hunts=1, wakes=0, hunger=0.05, sight=0.9, run=0.85, breeds=0.06), Traits(size=0.3, flies=1, speed=0.6)),
    ),
    # warm, wet, hardly any seasons: crowded with small slow things
    "island": Biome(
        Climate(rain=0.55, storms=0.6, warmth=0.75, swing=0.05, drying=0.3, growth=0.8, cover=0.7, sea=0.9),
        (Traits(size=0.12, speed=0.2, run=0.35, sight=0.2, breeds=1, cold=0.1, hunger=0.3), Traits(size=0.7, speed=0.12, run=0.25, herds=1, cold=0.4, breeds=0.15, sight=0.2),
         Traits(size=0.4, hunts=1, run=0.45, sight=0.4, hunger=0.12, breeds=0.15), Traits(size=0.2, flies=1, speed=0.8, herds=0.6)),
    ),
    # snow most of the year: few, large, moving together, everything on one short summer
    "snowfield": Biome(
        Climate(rain=0.4, storms=0.4, warmth=0.25, swing=0.45, drying=0.15, growth=0.5, cover=0.35, sea=0.3),
        (Traits(size=0.2, cold=0.9, breeds=0.5, hunger=0.25, run=0.68, sight=0.4), Traits(size=0.9, cold=1, herds=1, speed=0.6, hunger=0.25, breeds=0.12, run=0.65, sight=0.4),
         Traits(size=0.6, hunts=1, cold=1, herds=0.3, sight=0.8, run=0.78, hunger=0.07, breeds=0.1), Traits(size=0.2, flies=1, cold=0.9)),
    ),
}  # fmt: skip

# Never trained on (held_out): the test of whether a model reads climates or remembers them. Mild, wet, with real seasons.
HILLS = Biome(
    Climate(rain=0.45, storms=0.35, warmth=0.62, swing=0.3, drying=0.35, growth=0.75, cover=0.7, sea=0.55),
    (Traits(size=0.16, breeds=0.9, run=0.5, sight=0.3, cold=0.3), Traits(size=0.6, herds=0.6, breeds=0.25, run=0.55, sight=0.45, hunger=0.35),
     Traits(size=0.45, hunts=1, run=0.62, sight=0.6, hunger=0.11, breeds=0.14, cold=0.4), Traits(size=0.15, flies=1, speed=0.8, herds=0.4)),
)  # fmt: skip


@dataclass
class Worlds:
    """B worlds at once."""

    seed: np.ndarray  # B: their draws
    t: np.ndarray  # B: steps
    climate: np.ndarray  # B x 8
    traits: np.ndarray  # B x SPECIES x traits
    ground: np.ndarray  # B x COLS: px from the top
    rain: np.ndarray  # B
    wind: np.ndarray
    warmth: np.ndarray
    water: np.ndarray  # px from the top
    column: np.ndarray  # B x COLS x (moisture, kind, growth, health, snow)
    creature: np.ndarray  # B x SLOTS x (alive, species, x, direction, energy, age, mode)

    def climates(self, name: str) -> np.ndarray:
        return self.climate[:, [f.name for f in fields(Climate)].index(name)]


MOIST, KIND, GROWTH, HEALTH, SNOW = range(5)
ALIVE, WHO, X, DIR, ENERGY, AGE, MODE = range(7)
NOISE_GLOBAL, NOISE_COLUMN, NOISE_SLOT = 8, 2, 5
NOISE = NOISE_GLOBAL + COLS * NOISE_COLUMN + SLOTS * NOISE_SLOT


def noise(seed: np.ndarray, t: np.ndarray) -> np.ndarray:
    """B x NOISE draws in [0, 1), of 24 bits."""
    x = garden.hash3(np.asarray(seed)[:, None], np.asarray(t)[:, None], np.arange(NOISE))
    return (x >> 8) / 2**24


def day_phase(w: Worlds) -> np.ndarray:
    return (w.t % DAY) / DAY


def year_phase(w: Worlds) -> np.ndarray:
    """0 at midwinter, 0.5 at midsummer."""
    return (w.t % (DAY * YEAR_DAYS)) / (DAY * YEAR_DAYS)


def daylight(w: Worlds) -> np.ndarray:
    return np.clip(0.5 - 0.6 * np.cos(2 * np.pi * day_phase(w)), 0, 1)


def summer(w: Worlds) -> np.ndarray:
    """-1 at midwinter, 1 at midsummer."""
    return -np.cos(2 * np.pi * year_phase(w))


def new(seeds, biomes: list[Biome], noise_seeds=None) -> Worlds:
    """A world from each seed, in its biome, at a time of year and day of its own."""
    n = len(seeds)
    c = np.stack([b.climate.array() for b in biomes])
    tr = np.stack([[s.array() for s in b.species] for b in biomes])
    column, creature = np.zeros((n, COLS, 5)), np.zeros((n, SLOTS, 7))
    ground, t = np.zeros((n, COLS)), np.zeros(n, np.int64)
    for k, (s, b) in enumerate(zip(seeds, biomes, strict=True)):
        rng = np.random.default_rng(s)
        ground[k] = garden.ground(s)
        t[k] = rng.integers(0, DAY * YEAR_DAYS)
        sown = rng.random(COLS) < b.climate.cover
        column[k, :, MOIST] = b.climate.rain
        column[k, sown, KIND] = rng.choice(4, int(sown.sum()), p=[0.5, 0.25, 0.15, 0.1]) + 1
        column[k, sown, GROWTH] = rng.uniform(0.3, 1, int(sown.sum()))
        column[k, :, HEALTH] = sown
        who = [SMALL, SMALL, SMALL, SMALL, LARGE, LARGE, LARGE, HUNTER, FLYER, FLYER]
        creature[k, : len(who), WHO] = who
        creature[k, : len(who), ALIVE] = 1
        creature[k, : len(who), X] = rng.uniform(COVER, W - COVER, len(who))
        creature[k, : len(who), DIR] = rng.choice([-1.0, 1.0], len(who))
        creature[k, : len(who), ENERGY] = 0.7
    w = Worlds(
        np.asarray(seeds if noise_seeds is None else noise_seeds), t, c, tr, ground, c[:, 0].copy(), np.zeros(n), c[:, 2].copy(),
        np.zeros(n), column, creature,
    )  # fmt: skip
    w.water = rest_level(w)
    w.column[garden.under_lake(ground, w.water[:, None])] *= np.array([1, 0, 0, 0, 1])
    return w


def rest_level(w: Worlds) -> np.ndarray:
    return w.ground.max(1) - LAKE_REST - SEA * w.climates("sea")


def _nearest(x: np.ndarray, who: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each slot, the signed gap in px to the nearest slot that who (B x SLOTS x SLOTS) admits, and its index: inf and
    -1 where there is none."""
    gap = x[:, None, :] - x[:, :, None]
    far = np.where(who, np.abs(gap), np.inf)
    j = far.argmin(2)
    some = np.isfinite(np.take_along_axis(far, j[..., None], 2)[..., 0])
    signed = np.take_along_axis(gap, j[..., None], 2)[..., 0]
    return np.where(some, signed, np.inf), np.where(some, j, -1)


def step(w: Worlds, action: np.ndarray) -> dict[str, np.ndarray]:
    """One step of every world, in place, under its button (an index into garden.ACTIONS). Returns what happened, B x SLOTS
    each: masks (born, parent, arrived, caught, starved, left, fed) and what each creature did before any of those ended it
    (mode, x, energy, bite); and the columns before the bites."""
    u = noise(w.seed, w.t)
    ug = u[:, :NOISE_GLOBAL]
    uc = u[:, NOISE_GLOBAL : NOISE_GLOBAL + COLS * NOISE_COLUMN].reshape(-1, COLS, NOISE_COLUMN)
    us = u[:, NOISE_GLOBAL + COLS * NOISE_COLUMN :].reshape(-1, SLOTS, NOISE_SLOT)
    press = {name: action == k for k, name in enumerate(garden.ACTIONS)}
    light, year = daylight(w), summer(w)
    _weather(w, ug, press, light, year)
    _columns(w, uc, ug, press, light)
    grown = w.column.copy()
    events = _creatures(w, us, ug, press, light)
    w.t = w.t + 1
    return {**events, "column": grown}


def _weather(w, ug, press, light, year):
    c = w.climates
    mean = np.clip(c("rain") * (1 - 0.3 * year * c("swing")), 0, 1)
    w.rain = np.clip(
        w.rain + 0.002 * (mean - w.rain) + 0.06 * c("storms") * (ug[:, 0] - 0.5) + 0.08 * press["RAIN"] - 0.1 * press["SUN"],
        0, 1,
    )  # fmt: skip
    toward = c("warmth") + 0.6 * c("swing") * year + 0.15 * (light - 0.5) - 0.1 * (w.rain - mean)
    w.warmth = np.clip(w.warmth + 0.004 * (toward - w.warmth) + 0.03 * press["SUN"], 0, 1)
    w.wind = np.clip(w.wind + 0.04 * (ug[:, 1] - 0.5), -2, 2)
    lowest = w.ground.max(1)
    drink = (
        0.002 * (rest_level(w) - w.water) - 0.02 * (w.rain - c("rain")) + 0.004 * w.warmth * light
    )
    w.water = np.clip(
        w.water + drink - 0.2 * press["RAIN"] + 0.3 * press["SUN"],
        lowest - LAKE_HIGH,
        lowest - LAKE_LOW,
    )


def _columns(w, uc, ug, press, light):
    """The step's third of the columns (THIRDS steps' worth of change at once)."""
    n = len(w.t)
    mine = THIRD[None] == (w.t % THIRDS)[:, None]
    c, col = w.climates, w.column
    rate = THIRDS * mine
    warm, rain, day = w.warmth[:, None], w.rain[:, None], light[:, None]
    freezing = np.clip((FROST - warm) * 8, 0, 1)
    fall = rate * 0.004 * rain * freezing
    melt = np.minimum(col[..., SNOW], rate * 0.004 * np.clip((warm - FROST) * 4, 0, 1))
    col[..., SNOW] = np.clip(col[..., SNOW] + fall - melt, 0, 1)
    dries = 0.0012 * c("drying")[:, None] * (0.5 + 2 * warm * day)
    soak = 0.003 * rain * (1 - freezing)
    col[..., MOIST] = np.clip(
        col[..., MOIST] * (1 - rate * dries) + rate * soak + 0.5 * melt
        + rate * 0.004 * (press["RAIN"].astype(float) - press["SUN"])[:, None],
        0, 1,
    )  # fmt: skip
    has = col[..., KIND] > 0
    pace = garden.GROWTH[col[..., KIND].astype(int)] * PLANT_PACE * c("growth")[:, None]
    open_ground = 1 - col[..., SNOW]
    wet = np.clip(col[..., MOIST] - 0.1, 0, 0.5) * 2
    warmth_helps = np.clip((warm - 0.15) * 2, 0, 1)
    centre = np.clip(COLS / 2 + 17 * w.wind + 24 * (ug[:, 5] - 0.5), 5, COLS - 6)[:, None]
    sown = press["SEED"][:, None] & (np.abs(np.arange(COLS) - centre) <= garden.SEED_REACH)
    gain = rate * (pace * day * wet * warmth_helps * open_ground + SURGE * sown)
    col[..., GROWTH] = np.where(has, np.clip(col[..., GROWTH] + gain, 0, 1), 0)
    col[..., HEALTH] = np.where(
        has,
        np.clip(col[..., HEALTH] + rate * 0.004 * (col[..., MOIST] - 0.06 - 0.04 * day), 0, 1),
        0,
    )
    drowned = garden.under_lake(w.ground, w.water[:, None], garden.DROWN)
    dead = has & mine & ((col[..., HEALTH] <= 0) | (col[..., GROWTH] < ROOT) | drowned)
    col[dead, KIND : HEALTH + 1] = 0
    ripe = (col[..., KIND] > 0) & (col[..., GROWTH] > 0.7)
    beside = np.zeros((n, COLS), bool)
    beside[:, 1:] |= ripe[:, :-1]
    beside[:, :-1] |= ripe[:, 1:]
    chance = (
        rate
        * np.where(beside, 0.003, 0.00008)
        * wet
        * warmth_helps
        * open_ground
        * 2
        * c("growth")[:, None]
    )
    sprout = (
        mine
        & (col[..., KIND] == 0)
        & ~drowned
        & (uc[..., 0] < np.where(sown, garden.SEED_CHANCE, chance))
    )
    col[..., KIND] = np.where(sprout, 1 + np.floor(uc[..., 1] * 4).clip(0, 3), col[..., KIND])
    col[..., GROWTH] = np.where(
        sprout, np.where(sown, garden.SEED_GROWTH, SPROUT), col[..., GROWTH]
    )
    col[..., HEALTH] = np.where(sprout, 1.0, col[..., HEALTH])


def _creatures(w, us, ug, press, light):
    cr, b = w.creature, np.arange(len(w.t))[:, None]
    alive = cr[..., ALIVE] > 0
    who = cr[..., WHO].astype(int)
    trait = lambda name: w.traits[b, who, TRAIT[name]]
    x, energy, mode = cr[..., X], cr[..., ENERGY], cr[..., MODE].astype(int)
    hunts, flies, size = trait("hunts") > 0.5, trait("flies") > 0.5, trait("size")
    prey_of = (
        hunts[:, :, None]
        & ~hunts[:, None, :]
        & ~flies[:, None, :]
        & (size[:, None, :] < PREY_RATIO * size[:, :, None])
    )
    both = alive[:, :, None] & alive[:, None, :]
    # the hunters caught prey now feeds: the nearest one to it
    caught = alive & (mode == CAUGHT)
    _, eater = _nearest(x, both & prey_of.transpose(0, 2, 1))
    fed = np.zeros_like(alive)
    meal = np.zeros_like(energy)
    for i, k in zip(*np.nonzero(caught & (eater >= 0)), strict=True):
        meal[i, eater[i, k]] += MEAL * size[i, k] / size[i, eater[i, k]]
        fed[i, eater[i, k]] = True
    energy = np.minimum(1, energy + meal)
    alive = alive & ~caught
    both = alive[:, :, None] & alive[:, None, :]
    # what each senses
    sight = trait("sight") * SIGHT
    hidden = (x < COVER) | (x > W - COVER)
    hungry = hunts & (energy < PEACE)
    threat, _ = _nearest(x, both & prey_of.transpose(0, 2, 1) & hungry[:, None, :])
    quarry, _ = _nearest(x, both & prey_of & ~hidden[:, None, :])
    kin, _ = _nearest(x, both & (who[:, :, None] == who[:, None, :]) & ~np.eye(SLOTS, dtype=bool))
    awake = np.where(trait("wakes") > 0.5, light[:, None] > 0.25, light[:, None] < 0.6)
    flees = np.abs(threat) < sight * np.where(mode == FLEE, 1.0, 0.6)  # it runs on until well away
    chases = (
        hungry
        & (np.abs(quarry) < sight * np.where(mode == HUNT, 1.0, 0.7))
        & ~((mode == HUNT) & (us[..., 4] < TIRES))
    )
    heeds = press["CALL"][:, None] & ~hunts & ~flies
    rests = ~awake & (energy > 0.35) & ~flies & ~heeds
    mode = np.where(flees, FLEE, np.where(chases, HUNT, np.where(rests, REST, GRAZE)))
    # where it goes
    d = np.where(cr[..., DIR] >= 0, 1.0, -1.0)
    d = np.where((mode == GRAZE) & (us[..., 0] < 0.02), -d, d)
    apart = (
        (mode == GRAZE)
        & (np.abs(kin) > GATHERED)
        & np.isfinite(kin)
        & (us[..., 1] < 0.2 * trait("herds"))
    )
    gathers = heeds & (mode == GRAZE) & (np.abs(kin) > GATHERED) & np.isfinite(kin)
    d = np.where(apart | gathers, np.sign(kin), d)
    d = np.where((mode == HUNT) & (quarry != 0), np.sign(quarry), d)
    # from a threat to the side away from it; one hard by the edge doubles back only when passed
    d = np.where((mode == FLEE) & (threat != 0), -np.sign(threat), d)
    d = np.where(d == 0, 1.0, d)
    deep = 1 - 0.4 * w.column[b, np.clip(x // COLUMN, 0, COLS - 1).astype(int), SNOW] * (
        1 - trait("cold")
    )
    pace = np.select(
        [mode == REST, (mode == FLEE) | (mode == HUNT) | gathers],
        [0 * x, trait("run") * RUN],
        trait("speed") * ROAM,
    )
    at = np.clip(x // COLUMN, 0, COLS - 1).astype(int)
    good = w.column[b, at, GROWTH] * (1 - w.column[b, at, SNOW]) > 0.1
    stays = (mode == GRAZE) & ~hunts & ~flies & good & (energy < SATED) & ~gathers
    pace = pace * np.where(flies, 2.0, deep) * np.where(stays, 0.1, 1.0)
    moved = x + d * pace
    ahead = np.clip(moved // COLUMN, 0, COLS - 1).astype(int)
    here = np.clip(x // COLUMN, 0, COLS - 1).astype(int)
    wet = garden.under_lake(w.ground[b, ahead], w.water[:, None]) & ~garden.under_lake(
        w.ground[b, here], w.water[:, None]
    )
    out = (moved < 20) | (moved > W - 20)
    blocked = ~flies & (wet | out)
    d = np.where(blocked, -d, d)
    x = np.where(alive & ~blocked, moved, x)
    # flyers cross the view and go
    left = alive & flies & ((x < -60) | (x > W + 60))
    # what it spends and eats
    cold = np.clip((FROST - w.warmth[:, None]) * 3, 0, 1) * (1 - trait("cold"))
    effort = np.select([mode == REST, (mode == FLEE) | (mode == HUNT)], [0.4, 1.8], 1.0)
    energy = energy - trait("hunger") * HUNGER * effort * (1 + cold)
    here = np.clip(x // COLUMN, 0, COLS - 1).astype(int)
    grazes = alive & ~hunts & (mode == GRAZE)
    energy = np.where(
        alive & flies, np.minimum(1, energy + 0.002), energy
    )  # it feeds beyond the view
    bites = np.zeros_like(energy)
    for k in range(SLOTS):  # one after another: two on a plant share it
        g = grazes[:, k] & ~flies[:, k]
        plant = w.column[b[:, 0], here[:, k]]
        reach = np.maximum(0, plant[:, GROWTH] - STUB) * (1 - 0.8 * plant[:, SNOW])
        bite = np.where(
            g, np.minimum(np.minimum(BITE, reach), np.maximum(0, 1 - energy[:, k]) / FEEDS), 0
        )
        w.column[b[:, 0], here[:, k], GROWTH] -= bite
        energy[:, k] += bite * FEEDS
        bites[:, k] = bite
    # the hunt's end: the prey's own draw
    gap_after, _ = _nearest(x, both & prey_of.transpose(0, 2, 1) & (mode == HUNT)[:, None, :])
    acts = {"mode": mode, "x": x.copy(), "energy": energy.copy(), "bite": bites}
    taken = alive & (np.abs(gap_after) < CATCH) & (us[..., 2] < CAUGHT_CHANCE)
    mode = np.where(taken, CAUGHT, mode)
    starved = alive & (energy <= 0) & ~taken
    alive = alive & ~starved & ~left
    age = cr[..., AGE] + 1
    # births: at most one a step a world, the first well-fed parent, into the first free slot
    parent = alive & ~taken & (energy > 0.85) & (us[..., 3] < trait("breeds") * BREED) & ~flies
    free = ~alive & ~caught
    can = parent.any(1) & (free.sum(1) > ROOM)
    p, f = parent.argmax(1), free.argmax(1)
    born = np.zeros_like(alive)
    i = np.nonzero(can)[0]
    born[i, f[i]] = True
    x[i, f[i]], who[i, f[i]], d[i, f[i]] = x[i, p[i]], who[i, p[i]], -d[i, p[i]]
    energy[i, p[i]] -= BIRTH_COSTS
    energy[i, f[i]] = BORN_WITH
    # wanderers: now and then one of a species the land lacks, seldom one more of those it has, into the first free
    # slot; CALL brings the small, the large and the flyers
    room = ~alive & ~born & ~caught
    lacks = ~(alive[:, :, None] & (who[:, :, None] == np.arange(SPECIES))).any(1)
    which = np.minimum(SPECIES - 1, (ug[:, 4] * SPECIES).astype(int))
    due = ug[:, 6] < np.where(lacks[b[:, 0], which], RETURN, WANDER)
    first = np.zeros_like(alive)
    first[b[:, 0], room.argmax(1)] = room.any(1)
    called = press["CALL"][:, None] & (us[..., 2] < garden.CALL_CHANCE)
    called = called & (alive.sum(1) < SLOTS - ROOM)[:, None]
    comes = room & (called | (first & due[:, None]))
    by_call = np.array([SMALL, LARGE, FLYER])[np.minimum(2, (us[..., 1] * 3).astype(int))]
    newcomer = np.where(called, by_call, which[:, None])
    side = np.where(ug[:, 7] < 0.5, 1.0, -1.0)[:, None]
    who = np.where(comes, newcomer, who)
    x = np.where(
        comes,
        np.where(newcomer == FLYER, W / 2 - side * (W / 2 + 10), W / 2 - side * (W / 2 - COVER)),
        x,
    )
    d = np.where(comes, side, d)
    energy = np.where(comes, COMES_WITH, energy)
    fresh = born | comes
    alive = alive | fresh
    cr[..., :] = (
        np.stack(
            [alive, who, x, d, energy, np.where(fresh, 0, age), np.where(fresh, GRAZE, mode)], -1
        )
        * alive[..., None]
    )
    parents = np.zeros_like(alive)
    parents[i, p[i]] = True
    return {
        **acts, "born": born, "parent": parents, "arrived": comes, "caught": taken, "starved": starved, "fed": fed,
        "left": left, "who": who, "direction": cr[..., DIR].copy(),
    }  # fmt: skip


def sample(rng: np.random.Generator) -> Biome:
    """A biome between and round the named ones: a mix of two, each number moved a little."""
    a, b = (BIOMES[k] for k in rng.choice(list(BIOMES), 2, replace=False))
    t = rng.beta(0.5, 0.5)

    def mix(p, q, kept=()):
        jitter = lambda: rng.normal(0, 0.05)
        return replace(p, **{
            f.name: float(np.clip((1 - t) * getattr(p, f.name) + t * getattr(q, f.name) + jitter(), 0, 1))
            for f in fields(p) if f.name not in kept
        })  # fmt: skip

    species = tuple(
        mix(p, q, ("hunts", "flies", "wakes")) for p, q in zip(a.species, b.species, strict=True)
    )
    return Biome(mix(a.climate, b.climate), species)


HELD_OUT = 0.35  # how near HILLS' climate a training climate may not come (Euclidean, over its eight numbers)


def held_out(c: Climate) -> bool:
    return bool(np.linalg.norm(c.array() - HILLS.climate.array()) < HELD_OUT)


def training_biome(rng: np.random.Generator) -> Biome:
    """A named biome half the time, else one between; never near HILLS."""
    while True:
        b = BIOMES[rng.choice(list(BIOMES))] if rng.random() < 0.5 else sample(rng)
        if not held_out(b.climate):
            return b
