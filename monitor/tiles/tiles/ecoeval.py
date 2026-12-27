"""How a model's worlds live beside the rule's, over years: the same lands under the rule (tiles.ecosystem), under the rule again with
other draws (its twin), and under the model in integers, as a chip runs it.

A step's loss does not show whether a world stays alive. The means here do; and as two runs of the rule itself differ by chance, the
model is judged by the twin: it does well where it is no further from the rule than the twin is.

    uv run python -m tiles.ecoeval                          # the model the page serves, on 32 lands a climate for 2 years
    uv run python -m tiles.ecoeval --model RUN --years 1    # a trained run's folder, in integers

The climates are the four worlds' and ecosystem.HILLS, which training keeps away from. The buttons are pressed as in training, the
same way under all three. For each climate it prints the mean number of each kind of animal, of columns with a plant, the plants'
growth summed over the land, and the animals caught in a year; +- is the standard error of the mean over the lands.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import ecointeger, ecolearn, ecomodel
from . import ecosystem as eco
from .chip import blob

CLIMATES = {**eco.BIOMES, "hills": eco.HILLS}
MEASURES = ("small", "large", "hunter", "flyer", "plants", "growth", "caught")
FIRST = ecolearn.SEEDS  # the first land's seed: training takes its own from under this
OTHER_DRAWS = 777_000  # from a land's seed to its twin's draws
EVERY = (
    40  # steps between two looks at the counts, which change slowly; catches are counted every step
)


@dataclass(frozen=True)
class Lands:
    """Which lands, in which order, for how long."""

    each: int  # a climate
    steps: int
    first: int = FIRST

    @property
    def seeds(self) -> np.ndarray:
        return np.tile(np.arange(self.first, self.first + self.each), len(CLIMATES))

    @property
    def biomes(self) -> list[eco.Biome]:
        return [b for b in CLIMATES.values() for _ in range(self.each)]


def counts(w: eco.Worlds) -> np.ndarray:
    """Each world's MEASURES but the last."""
    alive, who = w.creature[..., eco.ALIVE] > 0, w.creature[..., eco.WHO]
    kinds = [(alive & (who == k)).sum(1) for k in (eco.SMALL, eco.LARGE, eco.HUNTER, eco.FLYER)]
    column = w.column
    return np.stack([*kinds, (column[..., eco.KIND] > 0).sum(1), column[..., eco.GROWTH].sum(1)], 1)


def lived(
    lands: Lands, p: ecointeger.Params | None = None, twin: bool = False, its: slice = slice(None)
) -> np.ndarray:
    """Each land's MEASURES, over the whole time: under the model, or the rule if there is none. its: which of the lands. A land
    lives the same whatever others are stepped with it: the presses and draws are made for all of them."""
    seeds, biomes, n = lands.seeds[its], lands.biomes[its], len(lands.seeds)
    w = eco.new(seeds, biomes, noise_seeds=seeds + OTHER_DRAWS if twin else None)
    press, rng = ecolearn.Buttons(n, np.random.default_rng(1)), np.random.default_rng(2)
    student = None if p is None else ecointeger.Student(p)
    looks, caught = [], np.zeros(len(seeds))
    for i in range(lands.steps):
        action = press.next()[its]
        if student is None:
            eco.step(w, action)
        else:
            draws = ecolearn.draws(rng, n, "cpu")[its]
            student.step(ecomodel.State.of(w, action), draws).write(w)
            w.t = w.t + 1
        caught += (w.creature[..., eco.MODE] == eco.CAUGHT).sum(1)
        if i % EVERY == 0:
            looks.append(counts(w))
    years = lands.steps / (eco.DAY * eco.YEAR_DAYS)
    return np.column_stack([np.mean(looks, 0), caught / years])


def compared(lands: Lands, p: ecointeger.Params) -> dict[str, np.ndarray]:
    """The three, lands x MEASURES each: a climate of each to a core, for the model's step does not gain from more."""
    kinds = {"rule": (None, False), "twin": (None, True), "model": (p, False)}
    parts = [slice(k * lands.each, (k + 1) * lands.each) for k in range(len(CLIMATES))]
    with ProcessPoolExecutor(initializer=torch.set_num_threads, initargs=(1,)) as pool:
        runs = {
            n: [pool.submit(lived, lands, *how, its) for its in parts] for n, how in kinds.items()
        }
        return {n: np.concatenate([r.result() for r in those]) for n, those in runs.items()}


def table(lands: Lands, runs: dict[str, np.ndarray]) -> str:
    cell = lambda v: f"{v.mean():6.2f} +-{v.std(ddof=1) / len(v) ** 0.5:5.2f}"
    head = " " * 7 + "".join(f"{m:>15}" for m in MEASURES)
    out = []
    for k, climate in enumerate(CLIMATES):
        out += [climate, head]
        its = slice(k * lands.each, (k + 1) * lands.each)
        out += [
            f"  {name:5}" + "".join(f"{cell(v):>15}" for v in run[its].T)
            for name, run in runs.items()
        ]
    return "\n".join(out)


def main() -> None:
    a = argparse.ArgumentParser(
        prog="python -m tiles.ecoeval",
        description="A model's worlds beside the rule's, over years.",
    )
    a.add_argument(
        "--model",
        type=Path,
        default=blob.MODEL,
        help="a model's blob, or a trained run's folder (default: the one the page serves)",
    )
    a.add_argument("--years", type=float, default=2, help="default: %(default)s")
    a.add_argument(
        "--lands", type=int, default=32, help="a climate, 2 or more (default: %(default)s)"
    )
    a.add_argument(
        "--first",
        type=int,
        default=FIRST,
        help="the first land's seed (default: %(default)s, past training's)",
    )
    args = a.parse_args()
    lands = Lands(args.lands, round(args.years * eco.DAY * eco.YEAR_DAYS), args.first)
    if lands.each < 2 or lands.steps < 1:
        a.error("2 lands and a step at least")
    print(table(lands, compared(lands, blob.model(args.model))))


if __name__ == "__main__":
    main()
