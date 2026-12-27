"""The rule stepped as the chip steps it, for tests and for the page's golden hashes: the C is held to this, word for word.

A new world is tiles.ecostart's, from a biome and a 24-bit seed. The world's draws are ecosystem.noise's hash; the model's decisions
the same hash under a salted seed (`decisions`).
"""

import dataclasses
from collections.abc import Iterator

import numpy as np
import torch

from .. import dynamics, ecointeger, ecostart, integer
from .. import ecosystem as eco
from .program import YEAR_STEPS
from .state import COLS, DECISIONS, SEED, SLOTS, pack


def turns(t: int) -> list[int]:
    """The day's and the year's turn at step t, at 2**16 (ecointeger.Ints.turn)."""
    periods = (eco.DAY, YEAR_STEPS)
    return [((t % n * 65536 + n // 2) // n) & 0xFFFF for n in periods]


def draws(seed: int, t: int) -> np.ndarray:
    """The world's NOISE draws at step t, 24-bit."""
    return np.round(eco.noise(np.array([seed]), np.array([t]))[0] * integer.ONE).astype(np.int64)


def decisions(seed: int, t: int) -> np.ndarray:
    """The draws ecointeger.step takes (SLOTS + COLS x 6, 24-bit), from the world's hash under the seed salted with
    dynamics.DECISION_SALT: slot s's draw k is index 6 s + k, column c's one draw (its next kind) 6 SLOTS + c. The rule
    reads no other draw of a column: those are 0 here."""
    u = draws(seed ^ dynamics.DECISION_SALT, t)
    out = np.zeros((SLOTS + COLS, DECISIONS), np.int64)
    out[:SLOTS] = u[: SLOTS * DECISIONS].reshape(SLOTS, DECISIONS)
    out[SLOTS:, 0] = u[SLOTS * DECISIONS :][:COLS]
    return out


def start(biomes: list[eco.Biome], seed: int = SEED) -> tuple[ecostart.Start, ecointeger.Ints]:
    """A new world in each biome, and the same in the rule's integers, at its clocks and first draws, no button pressed."""
    w = ecostart.new([seed] * len(biomes), biomes)
    i = lambda a: torch.as_tensor(np.array(a))
    s = ecointeger.Ints(
        i(w.climate), i(w.traits), i(w.ground), i(w.glob), i(w.column), i(w.creature), i([turns(int(t)) for t in w.t]),
        i(w.t % eco.THIRDS), i(np.zeros(len(biomes), int)), i([draws(seed, int(t)) for t in w.t]),
    )  # fmt: skip
    return w, s


def lived(p: ecointeger.Params, biomes: list[eco.Biome], buttons: str) -> Iterator[ecointeger.Ints]:
    """The rule from each biome's start: that, then the state after a step under each button (a digit)."""
    w, s = start(biomes)
    yield s
    for k, button in enumerate(buttons):
        now = [(int(seed), int(t) + k) for seed, t in zip(w.seed, w.t, strict=True)]
        each = lambda f, now=now: torch.as_tensor(np.array([f(seed, t) for seed, t in now]))
        s = dataclasses.replace(
            s,
            turn=each(lambda _, t: turns(t)),
            third=each(lambda _, t: t % eco.THIRDS),
            action=torch.full((len(biomes),), int(button)),
            noise=each(draws),
        )
        s = ecointeger.step(p, s, each(decisions))
        yield s


def played(p: ecointeger.Params, biomes: list[eco.Biome], buttons: str) -> np.ndarray:
    """The state after each of those steps, packed: steps x biomes x the state's words."""
    _, *after = lived(p, biomes, buttons)
    return np.array([[pack(s, b) for b in range(len(biomes))] for s in after])
