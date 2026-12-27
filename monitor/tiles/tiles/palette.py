"""Each world's palette groups (tiles.canvas) as they are used: the fitted ones from world_groups.json, and how much a pixel of each
ink counts where a cell picks its group. tiles.palette_fit makes the file."""

from pathlib import Path

import numpy as np

from . import atlas, canvas, landscape, worlds

WORLD_FILE = Path(__file__).with_name("world_groups.json")
# inks by what they show
SUN = "SUN GLOW1 GLOW2"
SKY = " ".join(f"SKY{b}" for b in range(landscape.SKY_BANDS))
PEAKS = "ROCK_LIT ROCK_DARK ROCK_GULLY ROCK_LIT_H ROCK_DARK_H SNOW_LIT SNOW_DARK FAR_RANGE FOREST_MID FOREST_FAR"
CLOUDS = "CLOUD_LIT STORM_LIT"
ANIMALS = "FUR FUR_DARK BIG BIG_DARK HUNTER HUNTER_DARK WHITE BIRD"
PLANTS = "LEAF LEAF_DARK LEAF_LIT BARK BERRY BLOOM_RED BLOOM_GOLD"
FINE = "AURORA_LIT AURORA_DARK WATER_STREAK WATER_GLINT"
# How much a pixel of an ink counts where a cell picks its group, on the chip as in the fit (else 1). An animal's face is a few
# pixels against a cell of water, but it is what the eye follows. What lies flat over many cells must keep its colour in each:
# one that has it a little wrong is a block. Tufts, ripples and the rock's marks may go.
FLAT = "GRASS SNOW_LIT HAZE GRASS_FAR FOREST_FAR WATER_SKY WATER_ROCK WATER_DARK PINE"
INK_WEIGHTS = {PEAKS: 3, FLAT: 4, SKY: 4, CLOUDS: 4, SUN: 4, ANIMALS: 7, PLANTS: 4, FINE: 2}
# and how many times as much where the cell may have four inks of its own (tiles.live), if what it is of is what the eye goes to:
# where an animal stands before another or a bush there are five to seven colours, and it is the bush or the shore that should
# lose one; the same where a cloud's edge crosses the sun
LIVELY = {ANIMALS: 2, SUN + " MOON_SHADE": 3}
AKIN = 16  # a group may draw a cell if it has its commonest ink this nearly (canvas.Groups.of): the RMS of a channel under 10


def world_distance(w: worlds.World) -> np.ndarray:
    """Its inks' colour distances, over every season's four lights."""
    return canvas.distance(np.concatenate([worlds.keys(w, q << 14) for q in range(4)], 1))


def ink_weight() -> np.ndarray:
    out = np.ones(worlds.NINKS, np.int64)
    for names, w in INK_WEIGHTS.items():
        out[[worlds.I[n] for n in names.split()]] = w
    return out


def own_weight() -> np.ndarray:
    out = ink_weight()
    for names, times in LIVELY.items():
        out[[worlds.I[n] for n in names.split()]] *= times
    return out


def world_groups(name: str) -> canvas.Groups:
    """Its fitted groups: live.FIXED of the palette's."""
    dist = world_distance(atlas.WORLDS[name])
    return canvas.Groups.load(
        WORLD_FILE, name, dist=dist, akin=AKIN, weight=ink_weight(), own=own_weight()
    )
