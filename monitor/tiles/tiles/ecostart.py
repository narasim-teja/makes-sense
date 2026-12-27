"""A new world in integers: tiles.ecosystem.new as the chip follows it (c/eco_net.c is the same in C),
so a monitor can start a world from any seed with nothing kept for it but its biome's numbers.

The same rule: the ground is garden.ground's (four octaves of points a normal draw high, a line between them), a share of the
columns holds plants of the four kinds, ten creatures stand between the trees, the lake lies at the sea's height,
the time of year is the seed's. What differs is where the draws come from: numpy's generator there, here the world's own hash
(ecosystem.noise) under a salted seed, which a chip has already. So a seed gives another world here than there, of the same
kind (tests/test_ecostart.py compares the two over many). A normal draw is the sum of twelve even ones.

Units are ecointeger's. Every value fits 32 bits, shifts floor, and only numbers >= 0 are divided.
"""

from dataclasses import dataclass, fields

import numpy as np

from . import ecosystem as eco
from . import garden
from .ecointeger import P1, PX, T1, TQ, px, q24
from .integer import ONE, Q

SALT = 0x57A127ED  # a start's draws are not the world's own
SEEDS = 1 << 24  # a seed is 24 bits: next_seed's
SUM = 12  # even draws in a normal one: their variance is 1 / 12 each
SPANS, OCTAVES = (
    3,
    4,
)  # the ground's coarsest octave has 3 spans; each next twice as many, half as high
NQ = 12  # a point's height at 2**NQ
LEVEL, HEIGHT = 450, 30  # px: garden.ground's line and its unit
KINDS = (0.5, 0.75, 0.9)  # where the draw passes to the second, third and fourth kind of plant
GROWN = 0.3  # a plant's least growth at the start; the most is 1
MORE = round((1 - GROWN) * T1)  # what a whole draw adds to it, at 2**14
STARTERS = (*[eco.SMALL] * 4, *[eco.LARGE] * 3, eco.HUNTER, *[eco.FLYER] * 2)
ENERGY = 0.7
ABOVE = 1 << 19  # added to a height before it is divided, so that it is >= 0

# where each draw sits
POINTS = sum((SPANS << o) + 1 for o in range(OCTAVES))
TIME = 0
GROUND = 1  # SUM a point
COLUMN = GROUND + SUM * POINTS  # 3 a column: whether it is sown, the kind, the growth
CREATURE = COLUMN + 3 * eco.COLS  # 2 a slot: where, which way
DRAWS = CREATURE + 2 * eco.SLOTS


@dataclass
class Start:
    """B new worlds: ecointeger.Ints' arrays, with the step count and the draws' seed."""

    seed: np.ndarray  # B
    t: np.ndarray  # B
    climate: np.ndarray  # B x 8, at 2**14
    traits: np.ndarray  # B x SPECIES x traits
    ground: np.ndarray  # B x COLS, px at 2**16
    glob: np.ndarray  # B x 4
    column: np.ndarray  # B x COLS x 5
    creature: np.ndarray  # B x SLOTS x 7


def draws(seed: int, n: int = DRAWS) -> np.ndarray:
    """A start's draws, 24-bit: ecosystem.noise of the salted seed, step after step."""
    steps = np.arange(-(-n // eco.NOISE))
    u = eco.noise(np.full(len(steps), seed ^ SALT), steps)
    return np.round(u * ONE).astype(np.int64).ravel()[:n]


def next_seed(seed: int, ms: int) -> int:
    """The seed of the world asked for at this ms of the monitor's count, after the world of `seed`."""
    return round(eco.noise(np.array([seed ^ SALT]), np.array([ms]))[0, 0] * ONE)


def normals(u: np.ndarray) -> np.ndarray:
    """Normal draws at 2**NQ, each from SUM even ones."""
    return (u.reshape(-1, SUM).sum(1) - SUM // 2 * ONE) >> (Q - NQ)


def heights(points: np.ndarray) -> np.ndarray:
    """garden.smooth_noise at each column's centre, at 2**(NQ + OCTAVES - 1), from its points' heights."""
    x = np.arange(eco.COLS) * garden.COLUMN + garden.COLUMN // 2
    over = eco.W - 1
    total, first = np.zeros(eco.COLS, np.int64), 0
    for o in range(OCTAVES):
        spans = SPANS << o
        p = points[first : first + spans + 1]
        first += spans + 1
        k, part = np.divmod(spans * x, over)
        total += (p[k] * over + (p[k + 1] - p[k]) * part) * (1 << (OCTAVES - 1 - o))
    return (total + ABOVE * over) // over - ABOVE


RISE, _rest = divmod(HEIGHT * P1, 1 << (NQ + OCTAVES - 1))  # px at 2**16 to a unit of heights
assert not _rest


def new(seeds, biomes: list[eco.Biome]) -> Start:
    """A world from each seed, in its biome, at a time of year and day of its own."""
    unit = lambda a: np.round(a * T1).astype(np.int64)
    climate = np.stack([unit(b.climate.array()) for b in biomes])
    traits = np.stack([[unit(s.array()) for s in b.species] for b in biomes])
    of = {f.name: climate[:, k] for k, f in enumerate(fields(eco.Climate))}
    n, share = len(biomes), ONE // T1
    ground, t = np.zeros((n, eco.COLS), np.int64), np.zeros(n, np.int64)
    glob = np.zeros((n, 4), np.int64)
    column = np.zeros((n, eco.COLS, 5), np.int64)
    creature = np.zeros((n, eco.SLOTS, 7), np.int64)
    for k, seed in enumerate(seeds):
        u = draws(int(seed))
        t[k] = u[TIME] % (eco.DAY * eco.YEAR_DAYS)
        ground[k] = LEVEL * P1 + heights(normals(u[GROUND:COLUMN])) * RISE
        water = ground[k].max() - eco.LAKE_REST * P1 - eco.SEA * of["sea"][k] * (P1 // T1)
        glob[k] = of["rain"][k] * share, 0, of["warmth"][k] * share, water
        sow, kind, more = u[COLUMN:CREATURE].reshape(-1, 3).T
        dry = ground[k] <= water + garden.SHORE * P1  # nothing grows under the lake
        sown = (sow < of["cover"][k] * share) & dry
        column[k, :, eco.MOIST] = of["rain"][k] * share
        column[k, :, eco.KIND] = sown * (1 + sum((kind >= q24(p)).astype(int) for p in KINDS))
        column[k, :, eco.GROWTH] = sown * (
            q24(GROWN) + (((more >> (Q - TQ)) * MORE) >> (2 * TQ - Q))
        )
        column[k, :, eco.HEALTH] = sown * ONE
        c, (where, way) = (
            creature[k, : len(STARTERS)],
            u[CREATURE:].reshape(-1, 2)[: len(STARTERS)].T,
        )
        c[:, eco.ALIVE], c[:, eco.WHO], c[:, eco.ENERGY] = 1, STARTERS, q24(ENERGY)
        c[:, eco.X] = px(eco.COVER) + (where >> (Q - PX)) * (eco.W - 2 * eco.COVER)
        c[:, eco.DIR] = np.where(way >= ONE // 2, 1, -1)
    return Start(np.asarray(seeds, np.int64), t, climate, traits, ground, glob, column, creature)
