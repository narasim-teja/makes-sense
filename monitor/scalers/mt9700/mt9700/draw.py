"""The register writes that draw in the OSD, as the HP M27f's firmware makes them: the rule c/osd_draw.c follows
(displays/hp_m27f/tests/test_display.py holds the two equal, byte by byte).

A write is (register, value, mask): the register becomes (what it was & ~mask) | value. The firmware writes 16-bit registers in one
access; here each byte is its own write, so the high byte goes first and the low byte, which completes the value, last.
"""

from . import osd

Write = tuple[int, int, int]


def write8(reg: int, value: int, mask: int = 0xFF) -> Write:
    return reg, value, mask


def write16(reg: int, value: int) -> list[Write]:
    return [write8(reg + 1, value >> 8), write8(reg, value & 0xFF)]


def port(target: int) -> Write:
    return write8(osd.PORT_SELECT, target, osd.PORT_MASK)


def load_font(slot: int, data: bytes) -> list[Write]:
    """A glyph's bytes (osd.pack_ram) into font RAM, from a slot's start: as the firmware's load_font (0x34455)."""
    return [
        write8(osd.FONT_MODE, 0x00, 0xC0),
        port(osd.PORT_ADDRESS),
        *write16(osd.PORT_DATA, osd.font_address(slot)),
        port(osd.PORT_FONT),
        *(write8(osd.PORT_DATA, b) for b in data),
    ]


def put_cell(cell: int, code: int, attribute: int) -> list[Write]:
    """A cell's attribute and code: as its put_char (0x3544C)."""
    address = [port(osd.PORT_ADDRESS), *write16(osd.PORT_DATA, cell)]
    return [
        *address,
        port(osd.PORT_ATTR),
        write8(osd.PORT_DATA, attribute),
        *address,
        port(osd.PORT_CODE),
        write8(osd.CODE_HIGH, code >> 8, 0x0F),
        write8(osd.PORT_DATA, code & 0xFF),
    ]


def palette(first: int, colours: list[tuple[int, int, int]]) -> list[Write]:
    """Entries from `first` on, each (red, green, blue), sent blue first: as its load_palette (0x40110)."""
    return [
        port(osd.PORT_PALETTE_INDEX),
        write8(osd.PORT_DATA, first),
        port(osd.PORT_PALETTE_B),
        *(write8(osd.PORT_DATA, v) for rgb in colours for v in reversed(rgb)),
    ]
