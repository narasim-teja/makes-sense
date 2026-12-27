"""The world as the chip's RAM holds it: a column in 4 words, a creature in 3 (`pack`), a biome's climate and traits in halves
(`lands`). tiles.chip.reference steps the rule in this form."""

from dataclasses import fields

import numpy as np

from .. import dynamics, ecointeger, ecostart, integer
from .. import ecosystem as eco
from .program import YEAR_STEPS

SEED = 600  # a biome's first world (START): its ground, start state and draws
COLS, SLOTS = eco.COLS, eco.SLOTS
CLIMATE, TRAITS = len(fields(eco.Climate)), len(eco.TRAIT)
GLOBALS = 4  # rain, wind, warmth, water
# a slot's own draws: mode, heading, caught, gone, parent, arrival (ecointeger.step's us[..., k])
DECISIONS = 6


# a column: its moisture with the kind above it, growth, health, snow (each at most 2**24: 25 bits)
COLUMN_WORDS, KIND_SHIFT = 4, 25
# a creature: x; its energy (26 bits, signed: a birth can take a parent's below 0) over heading left, mode and species;
# its age over whether it lives. A free slot is 0 throughout.
CREATURE_WORDS, ENERGY_SHIFT, LEFT_SHIFT, MODE_SHIFT = 3, 6, 5, 2
BIOME_WORDS = (CLIMATE + eco.SPECIES * TRAITS) // 2  # what the blob holds of a biome
LAND_WORDS = BIOME_WORDS + COLS  # what never changes: that and the ground
STATE_WORDS = GLOBALS + COLS * COLUMN_WORDS + SLOTS * CREATURE_WORDS


def within(v: np.ndarray, lo: int, hi: int, name: str) -> np.ndarray:
    assert lo <= v.min() and v.max() <= hi, f"{name} leaves the bits it is packed in"
    return v


def pack(s: ecointeger.Ints, k: int = 0) -> np.ndarray:
    """World k's changing state in STATE_WORDS words (uint32)."""
    one = integer.ONE
    c, e = s.column[k].numpy(), s.creature[k].numpy()
    columns = within(c[:, [eco.MOIST, eco.GROWTH, eco.HEALTH, eco.SNOW]], 0, one, "a column")
    columns = columns.copy()
    columns[:, 0] |= within(c[:, eco.KIND], 0, 4, "a kind") << KIND_SHIFT
    alive = e[:, eco.ALIVE]
    assert not e[alive == 0].any(), "a free slot is not 0"
    assert (np.abs(e[:, eco.DIR]) == alive).all(), "a creature heads neither way"
    low = within(e[:, eco.WHO], 0, eco.SPECIES - 1, "a species")
    low = low | within(e[:, eco.MODE], 0, eco.CAUGHT, "a mode") << MODE_SHIFT
    low = low | (e[:, eco.DIR] < 0).astype(np.int64) << LEFT_SHIFT
    creatures = np.stack(
        [
            within(e[:, eco.X], -(2**31), 2**31 - 1, "x"),
            within(e[:, eco.ENERGY], -(2**25), 2**25 - 1, "energy") << ENERGY_SHIFT | low,
            within(e[:, eco.AGE], 0, 2**31 - 1, "age") << 1 | alive,
        ],
        1,
    )
    words = np.concatenate([s.glob[k].numpy(), columns.ravel(), creatures.ravel()])
    return (words & 0xFFFFFFFF).astype(np.uint32)


def lands(biomes: list[eco.Biome]) -> np.ndarray:
    """What the blob keeps of each biome: its climate and traits, as RAM holds them."""
    w = ecostart.new([SEED] * len(biomes), biomes)
    rows = []
    for climate, traits in zip(w.climate, w.traits, strict=True):
        numbers = within(np.concatenate([climate, traits.ravel()]), 0, 2**15 - 1, "a trait")
        rows.append(np.frombuffer(numbers.astype("<i2").tobytes(), "<u4"))
    return np.array(rows)


def defines() -> dict[str, int]:
    """chip.h's names for how the state is packed and where its draws are."""
    return {
        "ECO_SEED": SEED,
        "ECO_BIOME_WORDS": BIOME_WORDS,
        "ECO_LAND_WORDS": LAND_WORDS,
        "ECO_STATE_WORDS": STATE_WORDS,
        "ECO_COLUMN_WORDS": COLUMN_WORDS,
        "ECO_CREATURE_WORDS": CREATURE_WORDS,
        "ECO_KIND_SHIFT": KIND_SHIFT,
        "ECO_ENERGY_SHIFT": ENERGY_SHIFT,
        "ECO_LEFT_SHIFT": LEFT_SHIFT,
        "ECO_MODE_SHIFT": MODE_SHIFT,
        "ECO_COLS": COLS,
        "ECO_SLOTS": SLOTS,
        "ECO_CLIMATE": CLIMATE,
        "ECO_TRAITS": TRAITS,
        "ECO_GLOBALS": GLOBALS,
        "ECO_YEAR": YEAR_STEPS,
        "ECO_NOISE_GLOBAL": eco.NOISE_GLOBAL,
        "ECO_NOISE_COLUMN": eco.NOISE_COLUMN,
        "ECO_NOISE_SLOT": eco.NOISE_SLOT,
        "ECO_DECISIONS": DECISIONS,
        "ECO_DECISION_SALT": dynamics.DECISION_SALT,
    }
