"""What the firmware uses of the OSD, and so what it leaves free: windows and font slots.

Everything is computed from the code with `Program.contexts`: each call's
arguments are resolved through its callers, and contexts in which a call
cannot run drop out. What stays unresolved is reported, never dropped. A use the code does not show this way is in SEEN.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

from aeon.memory import accesses
from aeon.program import Program
from mt9700.osd import WINDOWS, cell_bytes

from . import osd

# The firmware's glyph codes: put_char sends code bits 9:8; draw_text masks its slot to 10 bits. It writes slots below
# CODES when it draws text or loads a font; a 32-minute watch of every slot on the monitor saw it write none at or above it.
CODES = 0x400

# used, by the monitor itself, though no call here shows it
SEEN = {0: "the no-signal box, seen with the cable out"}

SET_WINDOW_ENABLE = 0xFE44  # (window, on): window +0x00 bit 0 = on != 0
SET_WINDOW_BASE = 0x10203  # (window, cell): window +0x10 = first cell
LOAD_FONT = 0x34455
CURRENT_WINDOW = 0xB000084D  # put_char draws into this window
TEXT_SLOT = 0xB00011E0  # draw_text's next free glyph slot


@dataclass
class Window:
    index: int
    cell_bases: set[int] = field(default_factory=set)  # set_window_base values
    shown: bool = False  # set_window_enable(w, 1) somewhere
    drawn_into: bool = False  # stored as the current window

    @property
    def unused(self) -> bool:
        """No call shows it or draws into it, and it was not seen in use."""
        return not (self.shown or self.drawn_into or self.index in SEEN)


@dataclass(frozen=True)
class Unresolved:
    at: int  # call or store address
    what: str


def windows(program: Program) -> tuple[list[Window], list[Unresolved]]:
    ws = [Window(i) for i in range(WINDOWS)]
    unresolved: list[Unresolved] = []
    for s in program.contexts(SET_WINDOW_ENABLE):
        w, on = s.arg(0), s.arg(1)
        if w is None or on is None:
            unresolved.append(Unresolved(s.ins.addr, f"set_window_enable({w}, {on})"))
        elif on:
            ws[w].shown = True
    for s in program.contexts(SET_WINDOW_BASE):
        w, cell = s.arg(0), s.arg(1)
        if w is None or cell is None:
            unresolved.append(Unresolved(s.ins.addr, f"set_window_base({w}, {cell})"))
        else:
            ws[w].cell_bases.add(cell)
    for a in accesses(program.instructions):
        if a.store and a.address == CURRENT_WINDOW:
            if a.value is None:
                unresolved.append(Unresolved(a.ins.addr, "current window = ?"))
            else:
                ws[a.value].drawn_into = True
    return ws, unresolved


@dataclass(frozen=True)
class FontLoad:
    at: int
    slot: int
    units: int  # slots covered: length / 27 (a 2-bpp cell takes 2, a 3-bpp cell 3)
    bpp: int
    src: int | None

    @property
    def slots(self) -> range:
        return range(self.slot, self.slot + self.units)


def font_loads(program: Program) -> tuple[list[FontLoad], list[Unresolved]]:
    loads, unresolved = [], []
    for s in program.contexts(LOAD_FONT):
        slot, src, length, mode = (s.arg(k) for k in range(4))
        if slot is None or length is None or mode is None:
            unresolved.append(Unresolved(s.ins.addr, f"load_font({slot}, {src}, {length}, {mode})"))
            continue
        loads.append(
            FontLoad(s.ins.addr, slot, length // cell_bytes(1), osd.bpp_of_mode(mode), src)
        )
    return loads, unresolved


def text_slot_starts(program: Program) -> tuple[set[int], list[Unresolved]]:
    """Where draw_text's slot cursor is set (it then grows upward per string)."""
    starts, unresolved = set(), []
    for a in accesses(program.instructions):
        if a.store and a.address == TEXT_SLOT:
            if a.value is None:
                unresolved.append(Unresolved(a.ins.addr, "text slot = ?"))
            else:
                starts.add(a.value)
    return starts, unresolved


def never_loaded(loads: Iterable[FontLoad]) -> list[range]:
    """Runs of slots below CODES that no font load ever writes."""
    used = {k for load in loads for k in load.slots}
    runs, k = [], 0
    while k < CODES:
        if k in used:
            k += 1
            continue
        j = k
        while j < CODES and j not in used:
            j += 1
        runs.append(range(k, j))
        k = j
    return runs
