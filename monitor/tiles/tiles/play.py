"""The model playing worlds, with what the picture keeps beside their states: the animals as they are shown (tiles.gait) and the ms since
each plant sprouted. What the palette's groups are fitted to.
"""

import numpy as np

from . import atlas, ecointeger, ecolearn, ecomodel, gait, garden, landscape, worlds
from . import ecosystem as eco
from .chip.program import STEP_MS


class Play:
    """Worlds of these names and seeds, each from its turn of the year and hour (0..1, from midwinter and midnight)."""

    def __init__(self, m, names, seeds, year, hour):
        self.m, self.worlds = m, [atlas.WORLDS[n] for n in names]
        self.w = eco.new(list(seeds), [eco.BIOMES[n] for n in names])
        days = np.floor(np.asarray(year) * eco.YEAR_DAYS).astype(int)
        self.w.t[:] = days * eco.DAY + np.round(np.asarray(hour) * eco.DAY).astype(int)
        self.rng = np.random.default_rng(list(seeds))
        self.since = np.full((len(names), garden.COLS), landscape.LANDED)
        self.cast = [
            [gait.begin(k, b, w.skins[b.who]) for k, b in enumerate(bs)]
            for w, bs in zip(self.worlds, self.beasts(), strict=True)
        ]

    def beasts(self):
        s = ecointeger.Ints.of(ecomodel.State.of(self.w, np.zeros(len(self.worlds), int)))
        return [worlds.beasts(c) for c in s.creature.numpy()]

    def step(self, press=0):
        """One step, under one button for all or one each."""
        n, w = len(self.worlds), self.w
        had = w.column[..., eco.KIND] > 0
        press = np.broadcast_to(press, n).copy()
        s = self.m.step(ecomodel.State.of(w, press), ecolearn.draws(self.rng, n, "cpu"))
        s.write(w)
        w.t = w.t + 1
        self.cast = [
            gait.step(c, b, x.skins)
            for c, b, x in zip(self.cast, self.beasts(), self.worlds, strict=True)
        ]
        now = w.column[..., eco.KIND] > 0
        self.since = np.where(now & ~had, 0, np.minimum(self.since + STEP_MS, landscape.LANDED))

    def view(self, i: int = 0, ms: int = STEP_MS, frame: int = 0) -> worlds.View:
        """World i, ms after its last step."""
        phase = min(landscape.GLIDE_ONE, ms * landscape.GLIDE_ONE // STEP_MS)
        since = np.minimum(self.since[i] + ms, landscape.LANDED)
        return worlds.View.of(
            self.w, self.worlds[i], i, cast=self.cast[i], frame=frame, phase=phase, sprouted=since
        )
