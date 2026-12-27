"""The far image: our C for the M27f's CPU, built and placed in the free flash past the firmware.

The stub's 4 KB sector is full, so everything else runs from the free flash past the firmware's image (the CPU runs code there:
~27 cycles a byte cold and ~1.16 an instruction from the cache, measured). It is written in C (`far/` beside this package),
compiled by GCC's OpenRISC backend and translated for the AEON (`aeon.gcc`, `aeon.openrisc`).

The image, from stub.FAR_AT (file 0xA3000): a header of four words (stub.FAR_MAGIC, the entry's address, the length of what
follows, its CRC-32), then the code and its constants. Its own RAM is ram.STATICS, all of it the C's statics; what else it uses
is in tiles.chip.plan. It runs on the caller's stack (the firmware's, as any call from the main loop does: 37 KB with at most
4.4 KB in use, measured); a small stack of its own would have to hold an interrupt's worst depth too, 2,128 bytes. RAM keeps its
contents through a soft power cycle by the power button (measured; not when the power is cut), so whenever the image's CRC is not the
one it last ran, it zeroes its statics, forgets the world it finds, gives the panel and the buttons back, and turns the far tick and
GRID's auto mode off: a new image never goes on with what an old one started (far_main).

The stub reaches it two ways (hp_m27f.mailbox: EXEC and the far tick), both a call of its entry with a request in r25. The entry
(`ENTRY`, OpenRISC assembly translated like the C) keeps r2-r9 and r11-r22 in a frame on the caller's stack (the stub keeps
r10), runs `far_main(request)`, and returns `far_answer` in r30 and r31, which EXEC answers as cycles and sum.

Everything the C needs to know about the chip comes from Python: `chip_header()` writes `chip.h` at build time from the modules
that define it, so no address is written twice.
"""

import zlib
from dataclasses import dataclass
from pathlib import Path

from aeon import gcc, openrisc, spr
from mt9700 import header as chip
from mt9700 import riu
from tiles.chip import header, plan

from . import buttons, display, firmware, mailbox, ram, research, stub
from .osd import FIRMWARE_WINDOWS

SOURCE = Path(__file__).resolve().parents[1] / "far"
SAVED = (2, *range(3, 10), *range(11, 23))  # what the entry keeps for the firmware
FRAME = 4 * len(SAVED)
BSS = range(ram.STATICS.at, ram.STATICS.end)  # the C's statics; zeroed by the image itself
CPU = spr.INCLUDE  # cpu.h
BREADCRUMB = 0x101D1C  # window 0 +0x1C, undecoded, past the mailbox: 1 while a request is served
# The far image's requests (EXEC's argument; the tick is request 0).
REQUESTS = {
    "TICK": mailbox.FAR_TICK_REQUEST,
    "ABOUT": 1,  # cycles = the image's length, sum = its CRC-32, read from its header in flash
    "SELFTEST": 2,  # cycles = the battery's hash from CYCLES' seed, sum = ticks it took
    "ECO": 16,  # the worlds (tiles.chip.program): CYCLES = op | argument << 8
}
# the program's files in the order they are linked: ours, then the shared ones
FILES = (
    *(SOURCE / n for n in ("main.c", "selftest.c", "display.c")),
    *(chip.SOURCE / n for n in ("osd_draw.c", "scaler.c")),
    *(header.SOURCE / n for n in (*header.PROGRAM, *header.PICTURE)),
)

ENTRY = "\n".join(
    [
        "# The far image's entry: request in r25, the stub's return in r9 (hp_m27f.far).",
        "\t.section .text",
        "\t.global far_entry",
        "far_entry:",
        f"\tl.addi r1, r1, -{FRAME}",
        *(f"\tl.sw {4 * k}(r1), r{r}" for k, r in enumerate(SAVED)),
        "\tl.jal far_main",
        "\tl.or r3, r25, r25",
        "\tl.movhi r27, ha(far_answer)",
        "\tl.addi r27, r27, lo(far_answer)",
        "\tl.lwz r30, 0(r27)",
        "\tl.lwz r31, 4(r27)",
        *(f"\tl.lwz r{r}, {4 * k}(r1)" for k, r in enumerate(SAVED)),
        "\tl.jr r9",
        f"\tl.addi r1, r1, {FRAME}",
        "",
    ]
)


def _defines() -> dict[str, int]:
    """What chip.h holds besides the shared C's names: the chip's, the stub's, the display's."""
    bus = riu.bus_address
    here = {
        "MAILBOX_CYCLES_LOW": bus(mailbox.CYCLES[0]),
        "MAILBOX_CYCLES_HIGH": bus(mailbox.CYCLES[1]),
        "BREADCRUMB": bus(BREADCRUMB),
        "TICK_PERIOD": firmware.TICK_PERIOD,
        "MS_COUNTER": firmware.MS_COUNTER,
        "GRID_AUTO": research.GRID_AUTO,
        "FAR_AT": stub.FAR_AT,
        "FAR_TICK": mailbox.FAR_TICK,
        "FIRMWARE_WINDOWS": len(FIRMWARE_WINDOWS),
        "KEYS_AT": stub.KEYS_AT,
        "FONTS_AT": stub.FONTS_AT,
        "ECO_R_STACK": plan.REPORT.index("STACK"),
        "PAINT_BYTES": 0x800,  # of stack painted below a request's frame, never below PAINT_FLOOR
        "PAINT_FLOOR": ram.SHARED.end,
        **{f"REQUEST_{k}": v for k, v in REQUESTS.items()},
    }
    return header.together(
        (here, spr.defines(), chip.defines(), display.defines(), buttons.defines())
    )


def chip_header() -> str:
    """chip.h: every address and constant the C uses, from the Python that defines it."""
    windows = ", ".join(map(str, FIRMWARE_WINDOWS))
    own = [
        *chip.c_source(),
        f"static const unsigned char firmware_windows[] = {{{windows}}};",
    ]
    return header.written(display.DISPLAY, _defines(), own)


@dataclass(frozen=True)
class Far:
    """The built image (header and program, to go at stub.FAR_AT) and its link."""

    image: bytes
    program: openrisc.Linked

    def __getitem__(self, name: str) -> int:
        return self.program[name]


def sources() -> tuple[dict[str, str], dict[str, str]]:
    """The C files and every header beside them, with chip.h written for them."""
    c = {f.name: f.read_text() for f in FILES}
    h = {
        f.name: f.read_text()
        for d in (CPU, *{f.parent: 0 for f in FILES})
        for f in sorted(d.glob("*.h"))
    }
    return c, {**h, "chip.h": chip_header()}


def build() -> Far:
    """The worlds' far image."""
    return built(*sources())


def built(c: dict[str, str], h: dict[str, str]) -> Far:
    """Compile, translate and place a far image from its C and headers; refuses one whose RAM does not fit."""
    asm = {**gcc.compile(c, h), "entry.s": ENTRY}
    program = openrisc.link(asm, base=stub.FAR_AT + stub.FAR_HEADER, ram=BSS)
    body = program.image
    head = b"".join(
        x.to_bytes(4, "little")
        for x in (stub.FAR_MAGIC, program["far_entry"], len(body), zlib.crc32(body))
    )
    return Far(head + body, program)
