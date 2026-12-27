"""Fits each world's palette groups (tiles.palette) to its cells as the model plays it: many lands, seasons, hours and weathers, the
buttons pressed at random. Run after a world's inks, shapes or colours change:

    uv run python -m tiles.palette_fit [WORLD ...]                # the model the page serves
    uv run python -m tiles.palette_fit --model M [WORLD ...]      # another: its blob, or a trained run's folder

It writes world_groups.json, and prints the mean cost a pixel on lands not fitted.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import repeat
from pathlib import Path

import numpy as np

from . import atlas, canvas, ecointeger, gait, garden, landscape, live, play, worlds
from .chip import blob
from .chip.program import STEP_MS
from .palette import (
    AKIN,
    ANIMALS,
    CLOUDS,
    PEAKS,
    PLANTS,
    SKY,
    SUN,
    WORLD_FILE,
    ink_weight,
    world_distance,
)

# Rain streaks lie over everything, a few pixels a cell: at full weight they would claim a colour in groups that need it for
# the scene. A streak's pixel counts one in this many.
RAIN_SHARE = 4


# How much a cell's pixels count in the fit, by what it shows (the most of those that hold; else 1).
TUFTS = "GRASS_LIT GRASS_DARK DRY"
SUN_WEIGHT = 10  # few cells, on a plain sky: one ring in a wrong ink is a square everyone sees
PATH_WEIGHT = 6  # its path on the water likewise, where it meets the far land most of all
PEAKS_WEIGHT = 5  # the sky behind a crest: a wrong band is a square against the plain sky beside it
CLOUDS_WEIGHT = 4  # the same at a cloud's edge, where the shapes are softer
ANIMAL_CELLS, PLANT_CELLS = (
    8,
    3,
)  # few, and no two alike; an animal goes everywhere, at the shore over the lake too
TURF_WEIGHT = 12  # a few kinds of cell, for its tufts repeat, but most of the ground
# the inks that must be there, each set with so many pixels at least, and the weight
WORLD_WEIGHTS = (
    ((SUN,), 1, SUN_WEIGHT),
    (("WATER_GLINT",), 1, PATH_WEIGHT),
    ((SKY, PEAKS), 4, PEAKS_WEIGHT),
    ((SKY, CLOUDS), 4, CLOUDS_WEIGHT),
    ((ANIMALS,), 1, ANIMAL_CELLS),
    ((PLANTS,), 1, PLANT_CELLS),
    (("GRASS", TUFTS), 12, TURF_WEIGHT),
)
SAME = 8  # a cell met more often than this counts no more
STARTS = 8  # searches, each from another draw of the cells: the best on the lands fitted is kept
ROUNDS, POLISH = 16, 12  # of a search on the cells drawn, then on all of them
SEARCHED, SUGGESTED = 60_000, 3000  # cells and candidate groups a search draws at most
WORKERS = 4  # searches at once: each holds some 3 GB
# the lands a world is fitted to and scored on, each from four times of the year
WORLD_FIT, WORLD_HELD = range(700, 708), range(720, 723)
WARM, APART, TAKES = 1200, 197, 12  # steps before the first view, and between two, of so many


def mean_cost(g: canvas.Groups, hists: np.ndarray) -> float:
    """The colour distance a pixel of these cells is drawn at, on the mean."""
    return (g.cost[canvas.choose(g, hists)] * hists).sum() / hists.sum()


def scattered(v: worlds.View, rng) -> worlds.View:
    """A view with its animals put anywhere: the model's keep to a few places in the days played here, a chip's come to all in time."""
    at = rng.integers(0, landscape.W * gait.U, len(v.cast))
    return replace(v, cast=[replace(w, x=int(x)) for w, x in zip(v.cast, at, strict=True)])


def world_views(m, name: str, lands):
    """A world as the model plays it on these lands from four times of the year, its buttons pressed at random."""
    starts = [(s, q / 4) for s in lands for q in range(4)]
    n = len(starts)
    seeds, years = zip(*starts, strict=True)
    p = play.Play(m, [name] * n, seeds, years, np.linspace(0, 1, n, False))
    rng = np.random.default_rng(seeds[0])
    press = np.zeros(n, int)
    for take in range(TAKES):
        for i in range(APART if take else WARM):
            p.step(press if APART - i <= 15 else 0)
        for i in range(n):
            v = p.view(i, int(rng.integers(0, STEP_MS)))
            yield scattered(v, rng) if take & 1 else v
        press = rng.integers(0, len(garden.ACTIONS), n)


def world_histograms(m, name: str, lands) -> np.ndarray:
    views = world_views(m, name, lands)
    out = np.concatenate(
        [canvas.histograms(canvas.cells(worlds.inks(v)), worlds.NINKS) for v in views]
    )
    out[:, landscape.I["RAIN"]] //= RAIN_SHARE
    return out


def world_cells(hists: np.ndarray) -> np.ndarray:
    """The kinds of cell among these, each times how often it was met and what it shows."""
    count = lambda names: hists[:, [worlds.I[n] for n in names.split()]].sum(1)
    weight = np.ones(len(hists), np.int64)
    for sets, least, w in WORLD_WEIGHTS:
        shows = np.logical_and.reduce([count(names) >= least for names in sets])
        weight = np.where(shows, np.maximum(weight, w), weight)
    kinds, first, met = np.unique(hists, axis=0, return_index=True, return_counts=True)
    return kinds * (np.minimum(met, SAME) * weight[first])[:, None]


def search(cells: np.ndarray, dist: np.ndarray, start: int) -> tuple[float, np.ndarray]:
    """(cost, groups) of one search: from the greedy choice, in rounds the groups least missed give way to candidates for the
    cells drawn worst, and every group takes the inks that draw its cells best; then the same last step on all the cells.
    Every draw is seeded and every count and cost whole (floats only multiply faster), so a run gives the same groups again."""
    cells = cells[np.random.default_rng(start).permutation(len(cells))].astype(np.float64)
    rng = np.random.default_rng(0)
    some = lambda a, most: a if len(a) <= most else a[rng.choice(len(a), most, replace=False)]
    drawn = some(cells, SEARCHED)
    cand = some(canvas.commonest(drawn), SUGGESTED)
    per_cand = (drawn * ink_weight()) @ dist[:, cand].min(2).astype(np.float64)
    groups = cand[canvas.greedy(per_cand, live.FIXED)]
    for r in range(ROUNDS):
        if r < ROUNDS - 4:
            groups = replaced(groups, drawn, cand, per_cand, dist)
        groups = settled(groups, drawn, dist)[1]
    tries = []
    for _ in range(POLISH):
        cost, after = settled(groups, cells, dist)
        tries.append((cost, groups))
        groups = after
    tries.append((settled(groups, cells, dist)[0], groups))
    return min(tries, key=lambda t: t[0])


def replaced(groups, cells, cand, per_cand, dist) -> np.ndarray:
    """The groups, the tenth of them least missed each changed for a candidate that gains clearly more than it loses."""
    g = canvas.Groups.of(groups, dist, AKIN, ink_weight())
    at, pick = np.arange(len(cells)), canvas.choose(g, cells)
    costs = cells @ g.cost.T.astype(np.float64)
    each = costs[at, pick].copy()
    costs[at, pick] = np.inf
    missed = np.bincount(pick, costs.min(1) - each, len(groups))
    groups = groups.copy()
    for j in np.argsort(missed, kind="stable")[: len(groups) // 10]:
        gain = np.maximum(each[:, None] - per_cand, 0).sum(0)
        k = int(gain.argmax())
        if gain[k] > 1.2 * missed[j]:
            groups[j], each = cand[k], np.minimum(each, per_cand[:, k])
    return groups


def settled(groups, cells, dist) -> tuple[float, np.ndarray]:
    """What these groups cost, and the groups with the inks that draw best the cells that chose each."""
    weight = ink_weight()
    g = canvas.Groups.of(groups, dist, AKIN, weight)
    pick = canvas.choose(g, cells)
    cost = (g.cost[pick] * cells).sum()
    after = groups.copy()
    for j in range(len(groups)):
        if (pick == j).any():
            after[j] = np.sort(best_inks(cells[pick == j].sum(0) * weight, groups[j], dist))
    return cost, after


def best_inks(mine: np.ndarray, inks: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """A group's inks, changed one at a time while that draws these pixels (of each ink) at a lower cost."""
    inks = inks.copy()
    cost = mine @ dist[:, inks].min(1)
    while True:
        before = cost
        for p in range(len(inks)):
            others = dist[:, np.delete(inks, p)].min(1)
            each = mine @ np.minimum(others[:, None], dist)
            if each.min() < cost:
                inks[p], cost = each.argmin(), each.min()
        if cost == before:
            return inks


def fit_world(hists: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """A world's groups for these cells: the best of STARTS searches (the first of equals)."""
    cells = world_cells(hists)
    with ProcessPoolExecutor(WORKERS) as pool:
        found = list(pool.map(search, repeat(cells), repeat(dist), range(STARTS)))
    return min(found, key=lambda t: t[0])[1]


def fit_worlds(p: ecointeger.Params, names) -> None:
    m = ecointeger.Student(p)
    every = json.loads(WORLD_FILE.read_text()) if WORLD_FILE.exists() else {}
    for name in names:
        hists = world_histograms(m, name, WORLD_FIT)
        dist = world_distance(atlas.WORLDS[name])
        groups = fit_world(hists, dist)
        held = mean_cost(
            canvas.Groups.of(groups, dist, AKIN, ink_weight()),
            world_histograms(m, name, WORLD_HELD),
        )
        every[name] = groups.tolist()
        print(f"{name}: {len(groups)} groups from {len(hists)} cells; mean cost {held:.2f} a pixel on held-out lands", flush=True)  # fmt: skip
        WORLD_FILE.write_text(json.dumps(dict(sorted(every.items())), separators=(",", ":")) + "\n")


def main() -> None:
    every = tuple(atlas.WORLDS)
    a = argparse.ArgumentParser(
        prog="python -m tiles.palette_fit",
        description="Fit worlds' palette groups to them as the model plays them.",
    )
    a.add_argument(
        "--model",
        type=Path,
        default=blob.MODEL,
        help="a model's blob, or a trained run's folder (default: the one the page serves)",
    )
    a.add_argument(
        "worlds", nargs="*", metavar="WORLD", help=f"of {', '.join(every)} (all, if none is named)"
    )
    args = a.parse_args()
    if unknown := set(args.worlds) - set(every):
        a.error(f"no world is called {', '.join(sorted(unknown))}")
    fit_worlds(blob.model(args.model), args.worlds or every)


if __name__ == "__main__":
    main()
