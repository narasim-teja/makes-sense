"""The stub's fonts routine (hp_m27f.stub.FONTS) on the emulator: every firmware path that writes OSD memory the picture
shares still does exactly what it did, and is counted. (tests/test_worlds_chip.py has the picture drawn again after one.)"""

import pytest
from aeon.emulate import Machine
from mt9700 import riu

from hp_m27f import access, firmware, patch, stub
from hp_m27f.image import LOAD_OFFSET, Image

RETURN = 0x7FFFF0  # a return address no code holds
RIU_POINTER = (
    0xB0001208  # where the firmware keeps the RIU's base (its accessors add twice the register)
)
STACK = 0xB000BF00
SELECT = 0x101C68  # osd.PORT_SELECT
LOAD_FONT, DRAW_TEXT, LOAD_GLYPH_BANK, LOAD_MENU_FONTS, OSD_INIT = (
    0x34455,
    0x35567,
    0x424E6,
    0x34DC5,
    0x35FA1,
)
INPUT_SIGNAL = (
    0x5BEC3  # "Input Signal" in flash (file 0x61EC3): the text of the firmware's signal messages
)
TEXT = 0xB0005000  # a string of ours in RAM
WAIT_FLAG = 0xB0001484  # the firmware's delay (0x237A5) spins until its tick interrupt clears this; it reads cleared


@pytest.fixture(scope="module")
def hooked(dump):
    return patch.patched(dump)


class Run:
    """The firmware's functions called in turn on one machine: RAM carries over; every RIU and RAM store is logged."""

    def __init__(self, image: bytes):
        self.image, self.ram, self.regs, self.log, self.hits = image, {}, {}, [], 0
        self._word(RIU_POINTER, riu.RIU_BASE)
        self.m = Machine(self._fetch, self._load, self._store)

    def _word(self, a, x):
        self.ram.update({a + i: (x >> 8 * i) & 0xFF for i in range(4)})

    def _fetch(self, pc):
        self.hits += pc in firmware.FONT_HOOKS
        return self.image[pc + LOAD_OFFSET : pc + LOAD_OFFSET + 4]

    def _load(self, a, w):
        if a == WAIT_FLAG:  # no interrupts on the emulator: the tick interrupt has always just run
            return 0
        if 0xB0000000 <= a < 0xB0010000:
            return int.from_bytes(bytes(self.ram.get(a + i, 0) for i in range(w)), "little")
        if a >= riu.RIU_BASE:
            return self.regs.get(a, 0)
        return int.from_bytes(self.image[a + LOAD_OFFSET : a + LOAD_OFFSET + w], "little")

    def _store(self, a, w, x):
        self.log.append((a, w, x))
        if 0xB0000000 <= a < 0xB0010000:
            self.ram.update({a + i: (x >> 8 * i) & 0xFF for i in range(w)})
        elif a >= riu.RIU_BASE:
            self.regs[a] = x

    def call(self, entry, *args, limit=20_000_000):
        self.m.regs[1], self.m.regs[9] = STACK, RETURN
        for r, x in zip(range(3, 9), args, strict=False):
            self.m.regs[r] = x
        self.m.run(entry, until=lambda pc: pc == RETURN, limit=limit)
        return self.m.regs[11]

    def count(self):
        return self._load(stub.FONTS_AT, 4)

    def trace(self):
        """Every store but the count's own."""
        return [s for s in self.log if not stub.FONTS_AT <= s[0] < stub.FONTS_AT + 4]


def both(dump, hooked, calls):
    """The same calls on the dump and on the hooked image: their answers, traces, and the hooked one's count."""
    plain, hook = Run(dump), Run(hooked)
    for r in (plain, hook):
        r.ram.update({TEXT + i: b for i, b in enumerate(b"Input Signal\0")})
    answers = [(plain.call(*c), hook.call(*c)) for c in calls]
    return answers, plain, hook


def test_only_the_hooked_calls_select_a_port_that_writes_what_the_picture_holds(dump):
    """Every port selection in the firmware resolves to a constant; those of the font port (3) and of osd_init's
    clears (4, 14) are exactly FONT_HOOKS. So no path writes glyph RAM unseen."""
    p = Image(dump).program
    sel = [a for a in access.accesses(p) if a.reg == SELECT and a.accessor.writes]
    assert sel and all(a.value is not None for a in sel)
    assert {a.at for a in sel if a.value in (3, 4, 14)} == set(firmware.FONT_HOOKS)
    assert not [a for a in access.accesses(p) if a.reg is None]


@pytest.mark.parametrize(
    "calls",
    [
        [(LOAD_FONT, 0x100, 0x8E280, 27, 0)],  # a 1-bpp glyph from flash
        [(LOAD_FONT, 0x2C6, 0x8E280, 54, 1)],  # a 2-bpp one
        [(DRAW_TEXT, 0, 0, INPUT_SIGNAL, 0, 0xA0)],  # the signal message's text, at its slot base
        [(DRAW_TEXT, 3, 1, TEXT, 0, 0xC0)],
        [(LOAD_GLYPH_BANK, 0x20, TEXT)],
        [(OSD_INIT,)],
    ],
    ids=[
        "load_font",
        "load_font_2bpp",
        "draw_text_signal",
        "draw_text",
        "load_glyph_bank",
        "osd_init",
    ],
)
def test_each_hooked_path_does_what_it_did_and_is_counted(dump, hooked, calls):
    answers, plain, hook = both(dump, hooked, calls)
    assert all(a == b for a, b in answers)
    assert hook.trace() == plain.trace()
    assert hook.count() == plain.hits > 0


def test_menus_and_signal_messages_again_and_again(dump, hooked):
    """A menu's fonts loaded, the signal message drawn, the menu again: three rounds on one machine."""
    rounds = [
        (LOAD_MENU_FONTS,),
        (DRAW_TEXT, 0, 0, INPUT_SIGNAL, 0, 0xA0),
        (DRAW_TEXT, 2, 2, TEXT, 0, 0x131),
    ] * 3
    answers, plain, hook = both(dump, hooked, rounds)
    assert all(a == b for a, b in answers)
    assert hook.trace() == plain.trace()
    assert hook.count() == plain.hits >= len(rounds)
