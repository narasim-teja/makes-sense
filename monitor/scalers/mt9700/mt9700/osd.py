"""The MT9700's on-screen display engine: registers, windows and font RAM.

The OSD is character-cell, not a framebuffer. The hardware composites up to
eight windows of 12x18-pixel cells over the picture. Each cell holds a code
and an attribute byte. The code picks a glyph in font RAM, drawn at 1, 2 or 3
bits per pixel through a 256-entry RGB palette.

Read from the HP M27f firmware's OSD code (`displays/hp_m27f`), then used on
that monitor. "Measured" below means seen on its screen. "Inferred" means it
fits the firmware's code and has not been seen.

One port reaches all OSD memory. Write a target to `PORT_SELECT` (bits 4:0),
then bytes to `PORT_DATA`:
- 0: address. A 16-bit write sets the RAM address the next port writes use.
- 1: code RAM. `CODE_HIGH` (bits 3:0) takes code bits 11:8; the firmware
  uses 9:8. `PORT_DATA` takes the low 8 bits.
- 2: attribute RAM, one byte per cell, which picks the cell's colours:
  - 1 bpp: the high nibble is the palette entry of pixel value 1 (the ink), the
    low nibble that of value 0 (the background). Measured.
  - 2 bpp: pixel value v shows palette entry (attribute & 0xFC) | v. With bit 0
    set, value 0 lets the picture through. Measured; bit 1 is not decoded.
  - 3 bpp: not decoded.
- 3: font RAM, 3 bytes per 24-bit word, most significant first.
- 0x0A: palette index. 0x0C / 0x0D: palette data for two palette sets, three
  bytes per entry in the order blue, green, red (measured).

The port only writes: reading `PORT_DATA` returns the last byte written
(measured).

Cells and glyphs are one memory: the address port 0 sets picks a cell for ports
1 and 2 and the same place in font RAM for port 3, so slot s lies under cells
font_address(s) to font_address(s + 1) - 1 (`slots_under`). Measured: loading
glyph 0x0A0 garbled cells 0x1000-0x1017 of a window, and writing those cells
garbled the glyph.
"""

CELL_W, CELL_H = 12, 18

PORT_DATA, CODE_HIGH, PORT_SELECT = 0x101C66, 0x101C67, 0x101C68
PORT_ADDRESS, PORT_CODE, PORT_ATTR, PORT_FONT = 0, 1, 2, 3
PORT_PALETTE_INDEX, PORT_PALETTE_B = 0x0A, 0x0D
PORT_MASK = 0x1F  # the bits of PORT_SELECT that pick the port
FONT_MODE = 0x101C6D  # bits 7:6, cleared before a glyph of 1 or 2 bpp is loaded
# The first code drawn at 2 bpp and the first at 3 bpp; every code below the first of them is 1 bpp.
FIRST_2BPP_CODE = 0x101C0A  # and at 0x101C0C the first at 3 bpp

# Other OSD-wide registers the firmware writes:
#   0x101C00  bits 1:0 cleared at OSD init and before palette writes
#   0x101C03  bits 0 and 2 set once, at OSD init (inferred: the OSD's enable)
#   0x101C6D  bits 7:6 set to 0x80 or 0x40 before some 2- and 3-bpp loads

# Windows: eight 0x20-byte register blocks. A higher window draws on top of a lower one (measured).
WINDOWS = 8
WINDOW_BASE, WINDOW_STRIDE = 0x101D00, 0x20
# A block's fields, by offset:
#   0x00  bit 0: shown; bit 1: set when placing a sub-window
#   0x03  bits 6, 7: set when placing a sub-window, cleared by page drawing (not decoded)
#   0x04  h_start, pixels
#   0x06  v_start, pixels (12 bits)
#   0x08  h_end = h_start + 12 * cols * zoom (14 bits); bits 15:14: zoom - 1 across (measured)
#   0x0A  v_end = v_start + 18 * rows * zoom (14 bits); bits 15:14: zoom - 1 down (measured)
#   0x0C  opacity, 6 bits, and again at 0x0D: 0x3F opaque, 0x1F about half (measured)
#   0x10  first cell in code and attribute RAM (14 bits)
#   0x12  row pitch, in cells
SHOWN = (0x00, 0x01)  # (offset, bit mask)


def window_register(window: int, offset: int) -> int:
    if not 0 <= window < WINDOWS:
        raise ValueError(f"window must be 0..{WINDOWS - 1}")
    return WINDOW_BASE + WINDOW_STRIDE * window + offset


# Font RAM ends at slot 0x620. On the HP M27f, glyphs loaded below it show as written, and every
# slot tried from it up shows the same noise whatever is loaded.
SLOTS = 0x620


def font_address(slot: int, bank: int = 0) -> int:
    """The address to write (port 0) before streaming a glyph to font RAM.

    One slot step is 3 address units, and a slot holds 27 bytes (one 1-bpp
    cell, 9 font-RAM words), so a unit is 3 words. A 2-bpp cell takes 2
    slots and a 3-bpp cell 3; its code is its first slot."""
    return ((((bank << 8) + slot) * 3 + 0x220) << 2) & 0xFFFC


SLOT_CELLS = font_address(1) - font_address(0)  # cell addresses one slot of font RAM spans


def slots_under(first: int, count: int) -> range:
    """The font slots that share memory with cells first .. first + count - 1 (none below slot 0's address)."""
    lo, hi = first - font_address(0), first + count - font_address(0)
    return range(max(0, lo // SLOT_CELLS), max(0, -(-hi // SLOT_CELLS)))


def attribute(group: int) -> int:
    """The cell attribute that picks four palette entries at 2 bpp: its top six bits are the group, and a pixel of value v then
    shows entry 4 * group + v. Bit 0 set makes value 0 see-through; bit 1 changes nothing. So 4 * group, opaque. Measured on an
    HP M27f over all 256 attributes."""
    return 4 * group


# ---- font RAM format ----------------------------------------------------------------
# A cell's pixels in raster order, bpp bits each, most significant first, in
# 24-bit words sent most significant byte first. So 1 bpp is two rows a word,
# 2 bpp one row, and 3 bpp eight pixels. Pixel values are 0 .. 2**bpp - 1.
# Measured at 1 and 2 bpp. At 3 bpp it is read from the firmware only: bands
# packed this way came out as a brick pattern on the HP M27f.

Rows = list[list[int]]  # CELL_H rows of CELL_W pixel values, leftmost first
BPPS = (1, 2, 3)


def cell_bytes(bpp: int) -> int:
    """Bytes per cell: 27, 54, 81 for 1, 2, 3 bpp."""
    return CELL_W * CELL_H * bpp // 8


def check_cell(rows: Rows, bpp: int) -> None:
    if bpp not in BPPS:
        raise ValueError(f"bpp must be one of {BPPS}")
    if len(rows) != CELL_H or any(len(r) != CELL_W for r in rows):
        raise ValueError(f"a cell is {CELL_H} rows of {CELL_W} pixels")
    if any(not 0 <= p < (1 << bpp) for r in rows for p in r):
        raise ValueError(f"pixel values must fit {bpp} bit(s)")


def check_cell_bytes(data: bytes, bpp: int) -> None:
    if bpp not in BPPS:
        raise ValueError(f"bpp must be one of {BPPS}")
    if len(data) != cell_bytes(bpp):
        raise ValueError(f"a {bpp}-bpp cell is {cell_bytes(bpp)} bytes, not {len(data)}")


def pack_ram(rows: Rows, bpp: int) -> bytes:
    """A cell as font-RAM bytes, ready for port 3."""
    check_cell(rows, bpp)
    bits = 0
    for p in (p for r in rows for p in r):
        bits = (bits << bpp) | p
    return bits.to_bytes(cell_bytes(bpp), "big")


def unpack_ram(data: bytes, bpp: int) -> Rows:
    check_cell_bytes(data, bpp)
    bits, n = int.from_bytes(data, "big"), CELL_W * CELL_H
    mask = (1 << bpp) - 1
    flat = [(bits >> (bpp * (n - 1 - i))) & mask for i in range(n)]
    return [flat[y * CELL_W : (y + 1) * CELL_W] for y in range(CELL_H)]
