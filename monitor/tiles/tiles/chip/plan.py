"""Where everything the program uses lies in RAM, in the regions a display gives (tiles.chip.ram.Regions).

- **The world** (`WORLD_HEAD`, then tiles.chip.state.pack) stays between steps, with what the program and its picture keep of it.
- **A step** runs in stages (`STAGES`), so that a tick can run one at a time. The creatures sense the columns as they were, and graze
  on them as they have become: so their body's network runs before the columns', their heads after. Each stage's areas may lie over
  those of a stage that is done.
- **The picture's tables** (tiles.chip.tables.AREAS) lie in the work region past the last byte any stage writes, always.
"""

import itertools
from dataclasses import fields
from functools import cache

from .. import ecomodel, gait
from .. import ecosystem as eco
from . import tables
from .blob import CHUNK_ROWS, LAYERS, WBUF, four, shapes
from .ram import Area, Regions, after, in_turn
from .state import (
    CLIMATE,
    COLS,
    COLUMN_WORDS,
    CREATURE_WORDS,
    GLOBALS,
    SLOTS,
    TRAITS,
)

STAGES = ("weather", "sense", "body", "col1", "col2", "columns", "act", "fate")
# the world's first words
WORLD_HEAD = (
    "MAGIC",
    "T",
    "SEED",
    "ACTION",
    "LAND",  # the biome, by its place in the blob
    "STEPS",
    "STAGE",
    "RUNNING",
    "DISPLAY",  # display.h's DISPLAY_WORD. The head begins the world's region, and this stays its ninth word
)
# What the C keeps count of (READ k answers word k). Times are in cycles.
REPORT = (
    "STEPS",
    "T",
    "LAST",  # the last step, its stages summed
    "MAX",  # the longest step
    "TOTAL",
    "STACK",  # bytes of stack the deepest request took, if the display measures it
    "FRAMES",  # frames drawn
    "FRAME_LAST",  # the last frame, its slices summed
    "FRAME_MAX",  # the longest frame
    "SLICE_MAX",  # the longest slice: what a tick holds the monitor's own firmware for, drawing
    "REDRAWS",  # times every cell was drawn again because somebody else wrote where our glyphs are (canvas_writes)
    *(f"STAGE_{name.upper()}" for name in STAGES),
)
THIRD = ecomodel.THIRD  # the most columns a step moves
SLOT = ("X", "ENERGY", "WHO", "MODE", "HEADING")  # a slot's words while a step runs


@cache
def plan(at: Regions) -> dict[str, Area]:
    """Every area, by name."""
    land = in_turn(
        at.world.at,
        ("head", 4 * len(WORLD_HEAD)),
        ("climate", 2 * CLIMATE),
        ("traits", 2 * eco.SPECIES * TRAITS),
        ("ground", 4 * COLS),
        ("glob", 4 * GLOBALS),
        ("column", 4 * COLS * COLUMN_WORDS),
        ("creature", 4 * SLOTS * CREATURE_WORDS),
        # what the program and its picture keep, at this world's sizes
        ("report", 4 * len(REPORT)),
        ("sprouted", 2 * COLS),  # ms since each column's plant sprouted (tiles.landscape.flight)
        ("gait", gait.BYTES * SLOTS),  # the animals as the picture has them (gait.c)
        ("row", 2 * tables.ROW_ROOM),  # the world's own numbers (tiles.chip.tables.art)
    )
    step = step_plan(at)
    return {
        **land,
        **step,
        # the picture's (tiles.chip.tables.AREAS): the work region past the last byte any stage writes
        **in_turn(
            max(a.end for a in step.values() if at.work.at <= a.at < at.work.end), *tables.AREAS
        ),
    }


def step_plan(at: Regions) -> dict[str, Area]:
    """What a step uses besides the world."""
    sh = shapes()
    hidden = lambda name, rows: rows * sh[name].outputs
    ends = lambda name, rows: 4 * rows * sh[name].outputs
    reads = lambda name, rows: rows * sh[name].step
    return {
        **in_turn(
            at.slots.at,
            ("pbuf", 8 * CHUNK_ROWS),  # a chunk's requantisation
            ("in_shift", max(sh[n].own for n in LAYERS if sh[n].first)),
            ("slot", 4 * SLOTS * len(SLOT)),
            ("eats", 2 * SLOTS),  # whom each slot could eat, a bit a slot
            ("masks", 4 * 3),  # who is there, who lives, who was caught, a bit a slot
        ),
        **in_turn(
            at.shared.at,
            ("sums", 2 * 4 * ecomodel.WIDTH),  # the shared part's sums: over every tap, and at the land's edge
            ("shared", 2 * four(ecomodel.CONTEXT + sh["glob0"].own)),  # context, common, pooled
            ("weather", ends("glob2", 1)),  # the globals' changes, the context
            ("body", hidden("body2", SLOTS)),
        ),
        "wbuf": Area(at.work.at, WBUF),
        # each stage's own, each area placed after those still in use when it is written
        **after(
            at.work.at + WBUF,
            ("glob0", hidden("glob0", 1), ()),
            ("glob1", hidden("glob1", 1), ("glob0",)),
            ("body_in", reads("body0", SLOTS), ()),
            ("body0", hidden("body0", SLOTS), ("body_in",)),
            ("body1", hidden("body1", SLOTS), ()),
            # the step's third with the columns beside it: 2 each side for the first layer's inputs, 1 for its outputs
            ("col_in", 2 * four((THIRD + 4) * sh["col1"].own), ()),
            ("col1", hidden("col1", THIRD + 2), ("col_in",)),
            ("col2", hidden("col2", THIRD), ()),
            ("col_out", ends("col_out0", THIRD), ("col2",)),
            ("kind_in", reads("kind0", THIRD), ("col_out",)),
            ("kind0", hidden("kind0", THIRD), ("kind_in",)),
            ("kind1", ends("kind1", THIRD), ("kind0",)),
            ("do0", hidden("do0", SLOTS), ()),
            ("do1", ends("do1", SLOTS), ("do0",)),
            ("fate_in", reads("fate0", SLOTS), ()),
            ("fate0", hidden("fate0", SLOTS), ("fate_in",)),
            ("fate1", hidden("fate1", SLOTS), ()),
            ("fate2", ends("fate2", SLOTS), ("fate1",)),
            ("come0", hidden("come0", SLOTS), ("fate2",)),
            ("come1", ends("come1", SLOTS), ("come0",)),
        ),
    }  # fmt: skip


# what is in use in WORK throughout: the weights' chunk within a step, the picture's always
KEPT = ("wbuf", *(name for name, _ in tables.AREAS))
# what is in use together besides what a step keeps throughout (KEPT, and WORLD, SLOTS and SHARED, which hold nothing else)
LIVE = (
    ("glob0", "glob1"),
    ("body_in", "body0"),
    ("body0", "body1"),
    ("col_in", "col1"),
    ("col1", "col2"),
    ("col2", "col_out", "kind_in", "kind0", "kind1"),
    ("do0", "do1"),
    ("fate_in", "fate0"),
    ("fate0", "fate1"),
    ("fate1", "fate2", "come0", "come1"),
)


def check(at: Regions) -> None:
    """Every area inside its region, those in use together apart."""
    p = plan(at)
    regions = (at.world, at.slots, at.shared, at.work)
    region = lambda a: next((u for u in regions if u.at <= a.at < u.end), None)
    for name, a in p.items():
        assert region(a) is not None and a.end <= region(a).end, name
        assert a.at % 4 == 0, name
    kept = [n for n, a in p.items() if n in KEPT or region(a) != at.work]
    for names in LIVE:
        spans = sorted((p[n].at, p[n].end, n) for n in (*kept, *names))
        for (_, end, a), (begins, _, b) in itertools.pairwise(spans):
            assert end <= begins, (a, b)


def needs() -> dict[str, int]:
    """The bytes each region must have."""
    room = 1 << 20  # far apart, so that an area's place says its region
    at = Regions(*(Area(k * room, room) for k in range(4)))
    ends = [max(a.end for a in plan(at).values() if a.at // room == k) for k in range(4)]
    return {f.name: -(-(end % room) // 4) * 4 for f, end in zip(fields(Regions), ends, strict=True)}


# ---------------------------------------------------------------- what the C reads


def defines(at: Regions) -> dict[str, int]:
    """chip.h's names for the places, the stages and the words."""
    check(at)
    names = {"W": WORLD_HEAD, "STAGE": STAGES, "S": SLOT}
    said = ("STEPS", "T", "LAST", "MAX", "TOTAL", "FRAMES", "FRAME_LAST", "FRAME_MAX", "SLICE_MAX", "REDRAWS", "STAGE_WEATHER")  # fmt: skip
    return {
        "ECO_STAGES": len(STAGES),
        "ECO_HEAD_WORDS": len(WORLD_HEAD),
        "ECO_REPORT": len(REPORT),
        "ECO_SLOT_WORDS": len(SLOT),
        **{f"ECO_{p}_{n.upper()}": k for p, those in names.items() for k, n in enumerate(those)},
        **{f"ECO_R_{n}": REPORT.index(n) for n in said},
        **{f"ECO_{name.upper()}_AT": a.at for name, a in plan(at).items()},
    }
