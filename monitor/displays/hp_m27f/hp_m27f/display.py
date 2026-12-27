"""The M27f as the worlds' shared C sees it (tiles.chip.header.Display), and the OSD window they are drawn in: far/display.c does what
tiles/c/display.h asks, and this module has its numbers.

The canvas is window 5, at the top left, filling the panel. The firmware never configures or shows that window
(hp_m27f.usage). Its glyphs go into font slots, some of which the firmware writes too: the program hears of that
(stub.FONTS) and draws again. The palette's 256 entries become ours whole, and the firmware loads its own again after
(THEME_LOADED).
"""

from mt9700 import osd
from tiles import canvas
from tiles.chip import plan
from tiles.chip.header import Display
from tiles.chip.ram import Area, Regions

from . import firmware, ram

WINDOW = 5
# Its fields we have not decoded (+0x00 above bit 0, +0x02, +0x0C, +0x14) take window 1's values, read live.
WINDOW_1_FIELDS = {0x00: 0x6664, 0x02: 0x8011, 0x0C: 0x3F3F, 0x14: 0x2666}
# Window 5 as read live before any write: every field 0 but these. +0x1C on is not written.
WINDOW_BEFORE = {0x02: 0x0011, 0x1C: 0x3000}
# Its first cell. Cells and glyphs are one memory (osd.slots_under): its cells lie over glyph slots from 0x150, which no font
# load of the firmware's writes (usage.never_loaded) and no firmware window's cells reach (tests/test_usage.py).
CELL_BASE = osd.font_address(0x150)
ZOOM = 4  # 480 x 270 art px fill the 1920 x 1080 panel

THEME_LOADED = 0xB000149F  # where select_palette_theme (0x40283) keeps the theme it last loaded; 0 makes it load again
THEME_TABLE = 0x88380  # the active theme's entries as the CPU sees flash (file 0x8E380)
THEME_ENTRIES = 16

BLOB_AT = 0xCB000  # the model's blob: CPU address (file 0xD1000), past the far image
BLOB_END = 0xF4000  # the firmware keeps data from here (file 0xFA000)


def codes() -> tuple[int, ...]:
    """The 2-bpp codes the canvas may use, in order (the solids first): every even code of font RAM but those whose slots lie
    under the canvas's own cells (osd.slots_under)."""
    under = osd.slots_under(CELL_BASE, canvas.CELLS)
    return tuple(c for c in range(0, osd.SLOTS, 2) if c not in under and c + 1 not in under)


DISPLAY = Display(
    regions=Regions(
        world=Area(ram.WORLD.at, ram.FONTS.at - ram.WORLD.at),  # the stub's words are at its end
        slots=ram.SLOTS,
        shared=ram.SHARED,
        work=ram.WORK,
    ),
    cycles_per_ms=firmware.TICK_PERIOD,
    codes=codes(),
    # tuned on the monitor: its firmware takes ~8 ms between two ticks, so ticks are scarce
    frame_ms=40,
    slice_ms=5,
    tick_ms=20,
)

# where each part of the program's RAM is
PLAN = plan.plan(DISPLAY.regions)


def defines() -> dict[str, int]:
    """What far/display.c reads of these."""
    return {
        "BLOB_AT": BLOB_AT,
        "CANVAS_WINDOW": WINDOW,
        "CANVAS_CELL_BASE": CELL_BASE,
        "CANVAS_ZOOM": ZOOM,
        "CANVAS_FIRST_CODE": DISPLAY.codes[0],
        **{f"CANVAS_FIELD_{off:02X}": v for off, v in WINDOW_1_FIELDS.items()},
        "CANVAS_BEFORE_02": WINDOW_BEFORE[0x02],
        "THEME_LOADED": THEME_LOADED,
        "THEME_TABLE": THEME_TABLE,
        "THEME_ENTRIES": THEME_ENTRIES,
    }


def placed(blob: bytes) -> tuple[int, bytes]:
    """The blob where the program looks for it, for hp_m27f.patch."""
    if BLOB_AT + len(blob) > BLOB_END:
        raise ValueError(
            f"the model's blob is {len(blob)} bytes; its flash has {BLOB_END - BLOB_AT}"
        )
    return BLOB_AT, blob
