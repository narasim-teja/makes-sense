"""The land the worlds stand on, and what the buttons are: its size in columns, its ground from a seed, its kinds of plant,
the lake's edge, and the numbers of a press. tiles.ecosystem has the rules that move a world; the model (tiles.ecomodel) and the
picture (tiles.worlds) read the same land.

Places are px of 960 x 540, the screen at half its size; x runs right and y down, so higher ground has a smaller number.
"""

import numpy as np

W, H = 960, 540
COLS = 80  # a column is the width of a cell of the monitor's overlay, 12 px
COLUMN = W // COLS  # px a column
ACTIONS = ("NONE", "RAIN", "SUN", "SEED", "CALL")  # the buttons; 0: none is pressed
GRASS, FLOWER, BUSH, TREE = range(1, 5)  # plant kinds (0: no plant)
GROWTH = np.array([0.0, 0.012, 0.009, 0.0045, 0.0018])  # a step at full light and water, by kind

SEED_REACH = 8  # SEED sows this many columns either side of where the wind carries it
SEED_CHANCE = 0.6  # a bare column's there, a step
SEED_GROWTH = 0.3  # how grown its seedlings are
CALL_CHANCE = 0.15  # CALL: a free slot's, a step, to take an arrival

COVER = 150  # px from the view's sides: where the trees that frame it end
SHORE = 1  # px: ground this far under the lake's surface is lake (nothing grows there; walkers turn back)
DROWN = 3  # px: a plant this far under drowns


def under_lake(ground, water, depth: float = SHORE):
    """Whether ground lies more than `depth` px under the lake's surface."""
    return ground > water + depth


def hash3(a, b, c) -> np.ndarray:
    """Every draw's hash: lowbias32 of three 32-bit words >= 0, which a chip computes with three multiplications."""
    u = lambda v: np.asarray(v, np.int64).astype(np.uint64)
    m = np.uint64(0xFFFFFFFF)
    x = (
        u(a) * np.uint64(0x9E3779B1) + u(b) * np.uint64(0x85EBCA77) + u(c) * np.uint64(0xC2B2AE3D)
    ) & m
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x7FEB352D)) & m
    x ^= x >> np.uint64(15)
    x = (x * np.uint64(0x846CA68B)) & m
    x ^= x >> np.uint64(16)
    return x.astype(np.int64)


def smooth_noise(rng, n: int, octaves: int, base: int) -> np.ndarray:
    """n heights: octaves of points a normal draw high, a line between them, each with twice the spans at half the height."""
    out = np.zeros(n)
    for o in range(octaves):
        k = base * 2**o
        pts = rng.standard_normal(k + 1)
        out += np.interp(np.linspace(0, k, n), np.arange(k + 1), pts) / 2**o
    return out


def ground(seed: int) -> np.ndarray:
    """The ground's line of a seed's land at each column's centre (px from the top)."""
    line = 450 + 30 * smooth_noise(np.random.default_rng(seed), W, octaves=4, base=3)
    return line[np.arange(COLS) * COLUMN + COLUMN // 2]
