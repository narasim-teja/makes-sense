"""How the M27f firmware drives the OSD: its routines, globals and flash assets.

The engine itself (registers, windows, font-RAM format) is `mt9700.osd`.
This module is what HP's firmware does with it, read from its code. It
draws text by rasterising each string into fresh glyphs at draw time, then placing those glyphs' codes in a window. Each fact carries
its evidence; "inferred" means it fits the code but has not been seen on
the screen.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from mt9700.osd import CELL_H, CELL_W, Rows, cell_bytes, check_cell, check_cell_bytes

from .image import Image


@dataclass(frozen=True)
class Routine:
    entry: int
    signature: str
    evidence: str


ROUTINES = [
    Routine(0x229A9, "printf(fmt, ...)", "every debug string reaches it in r3"),
    Routine(0x34DC5, "load_menu_fonts()", "prints <<<LOAD_...FONT>>>, calls load_font per page"),
    Routine(0x34455, "load_font(slot, src, length, mode)", "sets the font address, streams bytes"),
    Routine(0x4091B, "font_put_byte(byte, mode)", "buffers 3 (mode 0/1) or 9 (mode 2) bytes"),
    Routine(
        0x424E6,
        "load_glyph_bank(slot, src)",
        "the third font-port writer; slot + bank byte at 0xB00014E0",
    ),
    Routine(0x34CC5, "set_first_2bpp_code(code)", "writes 0x101C0A, mask 0xFFF"),
    Routine(0x34CB5, "set_first_3bpp_code(code)", "writes 0x101C0C, mask 0xFFF"),
    Routine(0x3544C, "put_char(col, row, code)", "port 0 addr, 2 attr, 0 addr, 1 code"),
    Routine(0x35567, "draw_text(col, row, string, flags, slot)", "rasterise, then put_char"),
    Routine(0x41BA0, "rasterise_text(string, flags) -> cells", "proportional layout"),
    Routine(0x41957, "glyph_metrics(char) -> metrics", "reads GLYPH_INDEX / GLYPH_DATA"),
    Routine(0x41983, "glyph_rows(char, rows[18])", "run-length rows"),
    Routine(0x40110, "load_palette(group, first, table, count)", "port 0x0A, then 0x0C / 0x0D"),
    Routine(0x40283, "select_palette_theme()", "calls load_palette with fixed tables"),
    Routine(0x35B4B, "place_window(h_pos, v_pos)", "writes window 1's h/v start/end"),
    Routine(0x3140F, "draw_menu_page()", "prints g_u8MenuPageIndex; page table at 0x6B698"),
    Routine(0x343A0, "set_attribute(attr)", "stores the byte put_char sends to port 2"),
    Routine(0x342F7, "set_text_slot_base()", "per menu page: 0xA0, 0xC0, 0x131, 0x1A0 or 0x01"),
    Routine(0xFE44, "set_window_enable(window, on)", "window +0x00 bit 0 = on != 0"),
    Routine(0x10203, "set_window_base(window, cell)", "window +0x10 = first cell"),
    Routine(0x35210, "hide_all_windows()", "set_window_enable(w, 0) for w in 0..7"),
    Routine(0x35162, "show_window(window)", "tail-calls set_window_enable(window, 1)"),
    Routine(0x35097, "hide_window(window)", "tail-calls set_window_enable(window, 0)"),
    Routine(0x40582, "place_subwindow(window, ...)", "windows 6 and 7, relative to window 1"),
    Routine(0x35FA1, "osd_init()", "window cell bases, 0x101C03 bits 0/2; called once at boot"),
]

# The windows it shows something in: all but ours (hp_m27f.display.WINDOW). It shows its no-signal box in window 0: with the cable
# out our window hid only once 0 was counted here (measured). No call that shows it is one hp_m27f.usage can follow.
FIRMWARE_WINDOWS = (0, 1, 2, 3, 4, 6, 7)

# RAM globals the routines use: 0xB000084D the current window (put_char), 0xB0000850 and 0xB0000851 its columns and rows,
# 0xB0000852 the current attribute byte (put_char), 0xB00011E0 the next free glyph slot (draw_text), 0xB00014E0 the font bank,
# a slot's bits 15:8 (load_font, draw_text).


# ---- the source format load_font reads from flash -------------------------------
# A stream of 12-bit words, two per byte triplet (b0, b1, b2). A is b0's low
# nibble then b1, and B is b0's high nibble then b2. The words run row by row,
# and within a row plane by plane (plane k = bit k of the pixel value): 1 bpp
# r0, r1, ...; 2 bpp r0p0, r0p1, r1p0, ...; 3 bpp r0p0, r0p1, r0p2, r1p0, ...
# font_put_byte (0x4091B) turns it into the font-RAM format (mt9700.osd);
# tests/test_source_format.py checks that against a transcription of its code.


def bpp_of_mode(mode: int) -> int:
    """load_font's mode argument: 0, 1, 2 stream 1, 2, 3-bpp cells."""
    return mode + 1


def _pixels(word: int) -> list[int]:
    """A 12-bit row word's pixels, leftmost (bit 11) first."""
    return [(word >> (CELL_W - 1 - x)) & 1 for x in range(CELL_W)]


def _plane_word(row: Sequence[int], plane: int) -> int:
    return sum(((p >> plane) & 1) << (CELL_W - 1 - x) for x, p in enumerate(row))


def pack_source(rows: Rows, bpp: int) -> bytes:
    check_cell(rows, bpp)
    words = [_plane_word(r, k) for r in rows for k in range(bpp)]
    out = bytearray()
    for a, b in zip(words[0::2], words[1::2], strict=True):
        out += bytes(((b >> 8) << 4 | (a >> 8), a & 0xFF, b & 0xFF))
    return bytes(out)


def unpack_source(data: bytes, bpp: int) -> Rows:
    check_cell_bytes(data, bpp)
    words: list[int] = []
    for b0, b1, b2 in zip(data[0::3], data[1::3], data[2::3], strict=True):
        words += [((b0 & 0xF) << 8) | b1, ((b0 >> 4) << 8) | b2]
    rows = []
    for y in range(CELL_H):
        planes = [_pixels(w) for w in words[y * bpp : (y + 1) * bpp]]
        rows.append([sum(px[x] << k for k, px in enumerate(planes)) for x in range(CELL_W)])
    return rows


def cells(image: Image, src: int, count: int, bpp: int) -> list[Rows]:
    """`count` cells in source format at `src`, as load_font would read them."""
    n = cell_bytes(bpp)
    return [unpack_source(image.read(src + n * k, n), bpp) for k in range(count)]


# ---- the proportional text font -------------------------------------------------
# glyph_metrics / glyph_rows read these. The index holds one halfword per
# code (code page << 8 | char), the glyph's offset into GLYPH_DATA in
# halfwords. A glyph is a metrics halfword, then run-length rows: each
# halfword's top 4 bits repeat its low 12 bits (one row, bit 11 = leftmost)
# that many times, until 18 rows. A count of 0 adds no rows.

GLYPH_INDEX, GLYPH_DATA = 0x973B0, 0x8F03C


@dataclass(frozen=True)
class Glyph:
    # low byte: left trim (bits 7:4; 0xF: rasterise_text treats it apart, not decoded), right trim (bits 3:0)
    metrics: int
    rows: Rows

    @property
    def advance(self) -> int:
        """Pixels rasterise_text moves on: 12 - left - right + 1 (measured)."""
        m = self.metrics & 0xFF
        return CELL_W - (m >> 4) - (m & 0xF) + 1


def glyph(image: Image, code: int) -> Glyph:
    p = GLYPH_DATA + 2 * image.u16(GLYPH_INDEX + 2 * code)
    metrics = image.u16(p)
    words: list[int] = []
    while len(words) < CELL_H:
        p += 2
        w = image.u16(p)
        words += [w & 0xFFF] * (w >> 12)
    return Glyph(metrics, [_pixels(w) for w in words[:CELL_H]])


# ---- palettes --------------------------------------------------------------------


def palette(image: Image, table: int, count: int) -> list[tuple[int, int, int]]:
    """load_palette sends bytes [2], [1], [0] of each 32-bit entry. Read as
    R, G, B, which gives plausible UI colours (inferred order)."""
    return [tuple(image.read(table + 4 * k, 3)[::-1]) for k in range(count)]
