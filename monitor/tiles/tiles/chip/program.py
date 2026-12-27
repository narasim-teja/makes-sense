"""The program round the worlds (tiles/c/program.c) in numbers: the requests it answers, and when steps start and frames are drawn.

A year lasts YEAR_MINUTES, or what a YEAR request says: a step starts every year / YEAR_STEPS (`step_every`). The model's clocks are
its step count, as in training, whatever the year's length (program.c says why).
"""

from .. import ecosystem as eco

YEAR_STEPS = eco.DAY * eco.YEAR_DAYS
YEAR_MINUTES = 40  # a year on the panel, unless a YEAR request sets another
YEAR_MOST = 7 * 24 * 60  # the longest a request may set


def step_every(minutes: int) -> int:
    """The ms from one step to the next when a year lasts this long."""
    return (minutes * 60_000 + YEAR_STEPS // 2) // YEAR_STEPS


STEP_MS = step_every(YEAR_MINUTES)

# Cells drawn together, a pass at a time (worlds.c picture_cells): the more, the less often each pass's code comes from flash into
# the CPU's instruction cache (8 KB on the AEON). They are held at once (228 bytes each), and a slice ends only between two such lots.
SLICE = 8

# The worlds' requests: op | argument << 8 (program.c says what each does).
OPS = {
    "STOP": 0,
    "START": 1,
    "STEPS": 2,
    "BUTTON": 3,
    "READ": 4,
    "HASH": 5,
    "RUN": 6,
    "SHOW": 7,
    "WORLD": 8,
    "CELLS": 9,
    "NEW": 10,
    "YEAR": 11,
}
REFUSED = 0xFFFFFFFF  # what a request answers when there is no world (START first), no such land or no picture


def defines(cycles_per_ms: int, frame_ms: int, slice_ms: int, tick_ms: int) -> dict[str, int]:
    return {
        "REFUSED": REFUSED,
        "ECO_YEAR_MINUTES": YEAR_MINUTES,
        "ECO_YEAR_MOST": YEAR_MOST,
        "LANDSCAPE_FRAME_MS": frame_ms,
        "LANDSCAPE_SLICE": SLICE,
        "LANDSCAPE_SLICE_CYCLES": slice_ms * cycles_per_ms,
        "LANDSCAPE_TICK_CYCLES": tick_ms * cycles_per_ms,
        # any other op stops
        **{f"ECO_OP_{name}": k for name, k in OPS.items() if name != "STOP"},
    }
