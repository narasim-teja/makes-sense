"""OSD registers, windows and the font-RAM format."""

import random

import pytest

from mt9700 import osd


def test_window_registers():
    assert osd.window_register(1, 0x04) == 0x101D24
    assert osd.window_register(7, 0x1F) == 0x101DFF  # eight windows fill the bank
    with pytest.raises(ValueError):
        osd.window_register(8, 0)


def test_font_address_formula():
    assert osd.font_address(0) == 0x220 << 2
    assert osd.font_address(1) - osd.font_address(0) == 3 << 2  # one 1-bpp glyph = 3 units
    assert osd.font_address(0, bank=1) == osd.font_address(256)


def test_slots_under_cells():
    # measured on the HP M27f: window cells 0x1000-0x1017 share memory with the 2-bpp glyph at code 0x0A0
    assert osd.slots_under(0x1000, 24) == range(0x0A0, 0x0A2)
    assert osd.slots_under(0x1000, 600) == range(0x0A0, 0x0D2)
    assert osd.slots_under(0x1001, 1) == range(0x0A0, 0x0A1)
    # cells below slot 0's address hold no glyph
    assert len(osd.slots_under(0x000, osd.font_address(0))) == 0
    for s in (0, 1, 0x150, 0x61F):
        assert osd.slots_under(osd.font_address(s), osd.SLOT_CELLS) == range(s, s + 1)


def test_ram_format_is_raster_pixels_msb_first():
    rows = [[0] * 12 for _ in range(18)]
    rows[0][0] = 1  # top-left pixel of a 1-bpp cell: the first bit sent
    assert osd.pack_ram(rows, 1)[:3] == bytes((0x80, 0, 0))
    rows[0][0] = 5  # 3 bpp: the first pixel's three bits lead the first word
    assert osd.pack_ram(rows, 3)[:3] == bytes((0xA0, 0, 0))


@pytest.mark.parametrize("bpp", osd.BPPS)
def test_ram_format_round_trips(bpp):
    rng = random.Random(bpp)
    rows = [[rng.randrange(1 << bpp) for _ in range(12)] for _ in range(18)]
    data = osd.pack_ram(rows, bpp)
    assert len(data) == osd.cell_bytes(bpp) == 27 * bpp
    assert osd.unpack_ram(data, bpp) == rows


def test_cells_that_do_not_fit_are_refused():
    with pytest.raises(ValueError):
        osd.pack_ram([[2] * 12] * 18, 1)
    with pytest.raises(ValueError):
        osd.pack_ram([[0] * 12] * 17, 1)
    with pytest.raises(ValueError):
        osd.unpack_ram(bytes(80), 3)
